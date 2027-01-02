"""Local reranking: put a shortlist of passages in a better order for a query.

The embedding model is good at finding the right passages and weak at ordering them. A small
reranker reads the query together with each passage and scores the pair, on this computer.

Two models are supported, both Apache-2.0 and loaded with transformers alone:

* ``yuanbao`` (default): ``Yuanbao-Search/Yuanbao-Reranker-0.6B``, a Qwen3 causal LM. The score
  is P("yes") against P("no") at the last position, with the prompt from its model card (0 to 1).
* ``ettin`` (lighter, English only): ``cross-encoder/ettin-reranker-150m-v1``, ModernBERT with
  the model's own small scoring head. The score is the raw logit (higher is better, unbounded).

With the llama.cpp runtime the default model runs in llama.cpp (see :mod:`evsearch.llama_rerank`);
otherwise this needs PyTorch. There is no MLX version. A request never downloads anything
(``evsearch pull --reranker`` does) and no code from a model repo runs. Weights load on the first
request and are released with the embedding model when idle.

* ``EVSEARCH_RERANK_MODEL`` = ``yuanbao`` | ``ettin`` | a local model folder.
* ``EVSEARCH_RERANK_DEVICE`` = ``cuda`` | ``xpu`` | ``mps`` | ``cpu`` (default: ``EVSEARCH_DEVICE``,
  else the first GPU). The CPU is used only when this variable asks for it: it is far too slow for
  search (about 22 s for 20 passages with the default model).
"""

from __future__ import annotations

import contextlib
import gc
import importlib.util
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Optional, Sequence

from .engine_common import cached_model_snapshot, pinned_revision

DEFAULT_RERANK_MODEL = "Yuanbao-Search/Yuanbao-Reranker-0.6B"
LIGHT_RERANK_MODEL = "cross-encoder/ettin-reranker-150m-v1"
RERANK_MODEL_ALIASES = {"yuanbao": DEFAULT_RERANK_MODEL, "ettin": LIGHT_RERANK_MODEL}

MAX_INPUT_TOKENS = 1024
BATCH_SIZE = 8

# The prompt from the Yuanbao model card.
_SYSTEM = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".'
)
_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query"
_PREFIX = f"<|im_start|>system\n{_SYSTEM}<|im_end|>\n<|im_start|>user\n"
_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"

# What `pull` downloads: never the ONNX or OpenVINO copies, pickles or Python files.
_MODEL_FILES = (
    "config.json",
    "model.safetensors",
    "tokenizer*",
    "special_tokens_map.json",
    "modules.json",
    "2_Dense/*.json",
    "2_Dense/model.safetensors",
    "3_LayerNorm/*.json",
    "3_LayerNorm/model.safetensors",
    "4_Dense/*.json",
    "4_Dense/model.safetensors",
)
# Free memory to ask for before loading in 16 bits: the peaks measured on an 8 GB card (1.3 and
# 0.45 GB) and a little room. fp32 weights take twice as much.
_NEEDED_BYTES_16BIT = {DEFAULT_RERANK_MODEL: 1_500_000_000, LIGHT_RERANK_MODEL: 600_000_000}
# The same for llama.cpp's 8-bit model and its working memory.
_NEEDED_MIB_LLAMA = 1500
_LLAMA_ONLY_DEFAULT = "With llama.cpp only the default rerank model runs; this one needs PyTorch."


class RerankError(Exception):
    """Reranking can't run now. ``status`` is the HTTP status the server answers with."""

    status = 503


class RerankNoRoom(RerankError):
    """The graphics card hasn't enough free memory at the moment."""


class RerankUnsupported(RerankError):
    """This installation can't rerank at all (MLX backend, or no PyTorch)."""

    status = 501


def resolve_rerank_model(name: Optional[str] = None) -> str:
    """The model id for ``name``, ``EVSEARCH_RERANK_MODEL`` or the default."""
    choice = (name or os.environ.get("EVSEARCH_RERANK_MODEL", "")).strip()
    if not choice:
        return DEFAULT_RERANK_MODEL
    if choice.lower() in RERANK_MODEL_ALIASES:
        return RERANK_MODEL_ALIASES[choice.lower()]
    if choice in RERANK_MODEL_ALIASES.values() or Path(choice).expanduser().is_dir():
        return choice
    raise ValueError(
        f"Unknown rerank model {choice!r}: use 'yuanbao', 'ettin' or the folder of a downloaded model."
    )


def download_rerank_model(name: Optional[str] = None, *, backend: Optional[str] = None) -> Path:
    """Fetch a reranker into the Hugging Face cache (the only place this module goes online).

    With the llama.cpp backend that is the GGUF file, and the path returned is the file.
    """
    model_id = resolve_rerank_model(name)
    if backend == "llama":
        from . import llama_rerank

        if model_id != DEFAULT_RERANK_MODEL:
            raise RerankUnsupported(_LLAMA_ONLY_DEFAULT)
        return llama_rerank.download()
    direct = Path(model_id).expanduser()
    if direct.is_dir():
        return direct.resolve()
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id, revision=pinned_revision(model_id), allow_patterns=list(_MODEL_FILES)))


def is_out_of_memory(exc: BaseException) -> bool:
    return isinstance(exc, MemoryError) or "out of memory" in str(exc).lower() or "not enough memory" in str(exc).lower()


class Reranker:
    """Loads one reranking model on first use and scores query and passage pairs."""

    def __init__(
        self,
        model_id: Optional[str] = None,
        *,
        backend: str,
        device: Optional[str] = None,
        load_lock: Any = None,
    ) -> None:
        # A bad setting fails the rerank request, not the server: embeddings must keep working.
        self._config_error: Optional[str] = None
        try:
            self.model_id = resolve_rerank_model(model_id)
        except ValueError as exc:
            self.model_id = (model_id or os.environ.get("EVSEARCH_RERANK_MODEL", "")).strip()
            self._config_error = str(exc)
        self.backend = backend
        self.device: Optional[str] = None
        self._device_pref = device
        # transformers sets process-wide defaults while it loads, so the server passes the embedding
        # engine's lock: the two models never load at the same moment.
        self._load_lock = load_lock if load_lock is not None else contextlib.nullcontext()
        self._lock = threading.RLock()
        self._model: Any = None
        self._tokenizer: Any = None
        self._head: Any = None
        self._kind: Optional[str] = None
        self._last_used_at = 0.0

    @property
    def is_loaded(self) -> bool:
        return self._model is not None

    @property
    def last_used_at(self) -> float:
        return self._last_used_at

    def download_gb(self) -> float:
        """About how much turning reranking on downloads."""
        if self.backend == "llama":
            return 0.6
        return 0.6 if self.model_id == LIGHT_RERANK_MODEL else 1.2

    def needed_mib(self) -> int:
        """Free graphics memory it asks for before loading."""
        if self.backend == "llama":
            return _NEEDED_MIB_LLAMA
        return round(_NEEDED_BYTES_16BIT.get(self.model_id, 1_500_000_000) / (1 << 20))

    def is_downloaded(self) -> bool:
        """Whether every file this needs is here. Never goes online."""
        if self.backend == "llama":
            from . import llama_rerank

            return (
                self._config_error is None and self.model_id == DEFAULT_RERANK_MODEL
                and llama_rerank.find_server() is not None and llama_rerank.gguf_path() is not None
            )
        try:
            path = self._model_path()
        except RerankError:
            return False
        needed = ["config.json", "tokenizer.json", "tokenizer_config.json"]
        if self.model_id == LIGHT_RERANK_MODEL:
            needed += ["modules.json", "2_Dense/model.safetensors", "3_LayerNorm/model.safetensors",
                       "4_Dense/model.safetensors"]
        return self._config_error is None and all((path / name).is_file() for name in needed)

    # --- lifecycle ----------------------------------------------------------------

    def pick_device(self) -> str:
        own = (self._device_pref or os.environ.get("EVSEARCH_RERANK_DEVICE", "")).strip().lower()
        shared = os.environ.get("EVSEARCH_DEVICE", "").strip().lower()
        if self.backend == "llama":
            return self._pick_llama_device(own, shared)
        from .engine_torch import pick_device

        try:
            device = pick_device(own or shared)
        except RuntimeError as exc:
            raise RerankError(str(exc).replace("EVSEARCH_DEVICE", "The chosen device")) from exc
        if device == "cpu" and own != "cpu":
            raise RerankError(
                "Reranking needs a GPU, and PyTorch sees none here (or EVSEARCH_DEVICE=cpu is set). "
                "Keep the embedding order, or set EVSEARCH_RERANK_DEVICE=cpu to rerank slowly on the CPU. "
                "(With a GPU in this computer, check that the PyTorch build supports it: see `evsearch info`.)"
            )
        return device

    def _pick_llama_device(self, own: str, shared: str) -> str:
        from . import llama_rerank

        if own == "cpu":
            return "cpu"
        if shared == "cpu" or llama_rerank.graphics_memory_mib() is None:
            raise RerankError(
                "Reranking needs a graphics card, and llama.cpp sees none here. Keep the embedding order, "
                "or set EVSEARCH_RERANK_DEVICE=cpu to rerank slowly on the processor."
            )
        return "gpu"

    def _model_path(self) -> Path:
        direct = Path(self.model_id).expanduser()
        if direct.is_dir():
            return direct.resolve()
        snapshot = cached_model_snapshot(self.model_id)
        if snapshot is None:
            raise RerankError(self._missing_message())
        return snapshot

    def _missing_message(self) -> str:
        alias = next((a for a, m in RERANK_MODEL_ALIASES.items() if m == self.model_id), self.model_id)
        return (
            f"The rerank model {self.model_id} is not downloaded, or its download is incomplete. "
            f"Run `evsearch pull --reranker {alias}`."
        )

    def _check_memory(self, device: str, fp32: bool) -> None:
        needed = _NEEDED_BYTES_16BIT.get(self.model_id, 0) * (2 if fp32 else 1)
        free: Optional[int] = None
        if device.startswith("cuda"):
            import torch

            torch.cuda.empty_cache()
            free = torch.cuda.mem_get_info(device)[0]
        elif device == "cpu":
            try:
                import psutil

                free = psutil.virtual_memory().available
            except ImportError:
                pass
        if free is not None and free < needed:
            raise RerankNoRoom(
                f"The rerank model does not fit in memory: it needs about {needed / 1e9:.1f} GB free on "
                f"{device}, which has {free / 1e9:.1f} GB."
            )

    def load(self) -> None:
        with self._lock:
            if self.backend == "mlx":
                raise RerankUnsupported(
                    "Reranking isn't supported on the MLX backend (Apple Silicon). Keep the embedding order."
                )
            if self._config_error is not None:
                raise RerankError(self._config_error)
            if self._model is not None:
                return
            if self.backend == "llama":
                self._load_llama()
                return
            if importlib.util.find_spec("torch") is None:
                raise RerankUnsupported(
                    "Reranking needs PyTorch, which isn't installed. On Windows and Linux, run the installer "
                    "again with EVSEARCH_GPU=auto (from a clone: `uv sync --extra torch`)."
                )
            path = self._model_path()
            device = self.pick_device()
            try:
                with self._load_lock:
                    self._load_weights(path, device)
            except RerankError:
                raise
            except Exception as exc:
                self.unload()
                if is_out_of_memory(exc):
                    raise RerankNoRoom(f"The rerank model does not fit in memory on {device}.") from exc
                if isinstance(exc, OSError):
                    raise RerankError(f"{self._missing_message()} ({exc})") from exc
                raise RerankError(f"Couldn't load the rerank model {self.model_id}: {exc}") from exc
            self._last_used_at = time.monotonic()

    def _load_llama(self) -> None:
        from . import llama_rerank

        if self.model_id != DEFAULT_RERANK_MODEL:
            raise RerankUnsupported(_LLAMA_ONLY_DEFAULT)
        server, gguf = llama_rerank.find_server(), llama_rerank.gguf_path()
        if server is None or gguf is None:
            raise RerankError(self._missing_message())
        device = self.pick_device()
        if device != "cpu":
            free = llama_rerank.graphics_memory_mib()
            if free is not None and free < _NEEDED_MIB_LLAMA:
                raise RerankNoRoom(
                    f"The rerank model does not fit in memory: it needs about {_NEEDED_MIB_LLAMA / 1000:.1f} GB "
                    f"free on the graphics card, which has {free * 1.048576 / 1000:.1f} GB."
                )
        try:
            self._model = llama_rerank.LlamaRerankModel(server, gguf, gpu=device != "cpu", max_tokens=MAX_INPUT_TOKENS)
        except (OSError, RuntimeError) as exc:
            raise RerankError(f"Couldn't start the rerank model: {exc}") from exc
        self._kind, self.device = "llama", device
        self._last_used_at = time.monotonic()

    def _load_weights(self, path: Path, device: str) -> None:
        import torch
        from transformers import AutoConfig, AutoModel, AutoModelForCausalLM, AutoTokenizer

        # fp16 on a GPU: cards before Ampere (such as the RTX 2060) only emulate bf16.
        dtype = torch.float32 if device == "cpu" else torch.bfloat16 if device.startswith("xpu") else torch.float16
        config = AutoConfig.from_pretrained(path, trust_remote_code=False, local_files_only=True)
        if config.model_type == "qwen3":
            loader = AutoModelForCausalLM
        elif config.model_type == "modernbert":
            loader = AutoModel
        else:
            raise RerankError(f"{self.model_id} is a {config.model_type} model; only qwen3 and modernbert rerankers work.")
        self._check_memory(device, dtype == torch.float32)
        tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=False, local_files_only=True)
        model = loader.from_pretrained(
            path, dtype=dtype, trust_remote_code=False, local_files_only=True, use_safetensors=True,
        )
        head = _load_cls_head(path).to(device, dtype=dtype).eval() if config.model_type == "modernbert" else None
        self._model = model.to(device).eval()
        self._tokenizer, self._head, self._kind, self.device = tokenizer, head, config.model_type, device

    def unload(self) -> None:
        with self._lock:
            loaded, kind = self._model, self._kind
            self._model = self._tokenizer = self._head = self._kind = None
            if loaded is None:
                return
            if kind == "llama":
                loaded.close()
                return
            gc.collect()
            import torch

            if (self.device or "").startswith("cuda") and torch.cuda.is_available():
                torch.cuda.empty_cache()
            elif (self.device or "").startswith("xpu"):
                torch.xpu.empty_cache()
            elif self.device == "mps":
                torch.mps.empty_cache()

    # --- scoring ------------------------------------------------------------------

    def rerank(self, query: str, documents: Sequence[str], top_n: Optional[int] = None) -> list[tuple[int, float]]:
        """``(index, relevance_score)`` for ``documents``, best first, cut to ``top_n``."""
        scores = self.score(query, documents)
        order = sorted(range(len(scores)), key=lambda i: (-scores[i], i))
        return [(i, scores[i]) for i in order[:top_n]]

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """One relevance score per document, in the order given."""
        with self._lock:
            # A llama-server that exited by itself (a driver reset, a game taking the card) is started again.
            if self._kind == "llama" and not self._model.running:
                self.unload()
            self.load()
            self._last_used_at = time.monotonic()
            try:
                if self._kind == "llama":
                    scores = self._model.score(query, list(documents))
                else:
                    run = self._score_yes_no if self._kind == "qwen3" else self._score_cls
                    scores = run(query, list(documents))
            except (ValueError, RerankError):
                raise
            except Exception as exc:
                if self._kind == "llama":
                    self.unload()
                    raise RerankError(f"llama.cpp couldn't rerank: {exc} Keep the embedding order.") from exc
                if not is_out_of_memory(exc):
                    raise
                device = self.device
                self.unload()
                raise RerankNoRoom(f"Reranking ran out of memory on {device}. Keep the embedding order.") from exc
            finally:
                self._last_used_at = time.monotonic()
            if not all(math.isfinite(s) for s in scores):
                raise RerankError("The rerank model returned a score that isn't a number.")
            return scores

    def _score_yes_no(self, query: str, documents: list[str]) -> list[float]:
        import torch

        tok = self._tokenizer
        encode = lambda text: tok.encode(text, add_special_tokens=False)  # noqa: E731
        head = f"{_PREFIX}<Instruct>: {_INSTRUCTION}\n\n<Query>: {query}\n\n<Document>: "
        if len(encode(head)) >= MAX_INPUT_TOKENS:
            raise ValueError(f"`query` is too long: it leaves no room for a document within {MAX_INPUT_TOKENS} tokens.")
        yes_no = [encode("yes")[0], encode("no")[0]]
        suffix = encode(_SUFFIX)
        rows = [
            encode(f"{_PREFIX}<Instruct>: {_INSTRUCTION}\n\n<Query>: {query}\n\n<Document>: {d}")[:MAX_INPUT_TOKENS] + suffix
            for d in documents
        ]
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id

        scores = [0.0] * len(rows)
        for batch in _batches(rows):
            width = max(len(rows[i]) for i in batch)
            # Padded on the left, so the last position is every row's last token and the model
            # only has to compute that one.
            ids = torch.tensor([[pad] * (width - len(rows[i])) + rows[i] for i in batch], device=self.device)
            mask = torch.tensor([[0] * (width - len(rows[i])) + [1] * len(rows[i]) for i in batch], device=self.device)
            positions = (mask.cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                logits = self._model(
                    input_ids=ids, attention_mask=mask, position_ids=positions, use_cache=False, logits_to_keep=1,
                ).logits
                probs = logits[:, -1, yes_no].float().softmax(dim=-1)[:, 0]
            for i, value in zip(batch, probs.cpu().tolist()):
                scores[i] = float(value)
        return scores

    def _score_cls(self, query: str, documents: list[str]) -> list[float]:
        import torch

        tok = self._tokenizer
        lengths = [len(d) for d in documents]
        scores = [0.0] * len(documents)
        for batch in _batches(lengths):
            inputs = tok(
                [query] * len(batch), [documents[i] for i in batch],
                padding=True, truncation="longest_first", max_length=MAX_INPUT_TOKENS, return_tensors="pt",
            ).to(self.device)
            with torch.inference_mode():
                cls = self._model(**inputs).last_hidden_state[:, 0]
                logits = self._head(cls)[:, 0].float()
            for i, value in zip(batch, logits.cpu().tolist()):
                scores[i] = float(value)
        return scores


def _batches(rows: Sequence[Any]) -> list[list[int]]:
    """Indices in batches of similar length, so short passages aren't padded to the longest."""
    size = (lambda i: rows[i]) if rows and isinstance(rows[0], int) else (lambda i: len(rows[i]))
    order = sorted(range(len(rows)), key=size)
    return [order[i:i + BATCH_SIZE] for i in range(0, len(order), BATCH_SIZE)]


def _load_cls_head(path: Path) -> Any:
    """The scoring head sentence-transformers saves beside a ModernBERT reranker: Dense, LayerNorm, Dense."""
    from safetensors.torch import load_file
    from torch import nn

    modules = json.loads((path / "modules.json").read_text(encoding="utf-8"))
    layers: list[Any] = []
    for module in modules[2:]:  # The transformer and the CLS pooling come first.
        folder = path / module["path"]
        config = json.loads((folder / "config.json").read_text(encoding="utf-8"))
        state = load_file(folder / "model.safetensors")
        kind = module["type"].rsplit(".", 1)[-1]
        if kind == "LayerNorm":
            layer = nn.LayerNorm(config["dimension"])
            prefix = "norm."
        elif kind == "Dense":
            layer = nn.Linear(config["in_features"], config["out_features"], bias=config["bias"])
            prefix = "linear."
        else:
            raise RerankError(f"Unsupported layer {kind!r} in the reranker's scoring head.")
        layer.load_state_dict({k.removeprefix(prefix): v for k, v in state.items()})
        layers.append(layer)
        if config.get("activation_function", "").endswith(".GELU"):
            layers.append(nn.GELU())
    return nn.Sequential(*layers)
