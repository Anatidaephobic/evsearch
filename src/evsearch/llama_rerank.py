"""The default rerank model on llama.cpp, so reranking needs no PyTorch.

A second ``llama-server`` child runs a GGUF conversion of ``Yuanbao-Search/Yuanbao-Reranker-0.6B``
(8-bit) with rank pooling. The conversion is a third party's (``ai-babai``), pinned to one commit.
Its prompt differs from the model card's by two line breaks, so scores are close to PyTorch's but
not equal.

Only the default model has a conversion that llama.cpp can score with; Ettin needs PyTorch.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, Sequence

from . import llama_runtime as lr
from .engine_common import pinned_revision

GGUF_REPO = "ai-babai/Yuanbao-Reranker-0.6B-GGUF"
GGUF_FILE = "Yuanbao-Reranker-0.6B-Q8_0.gguf"
# One passage is at most about 1,100 tokens with its prompt. Four are scored at a time.
_SERVER_ARGS = ("--reranking", "-c", "5120", "-b", "2048", "-ub", "2048", "-np", "4")
# What the server's prompt puts around a query, to know how much room a passage has.
_PROMPT_HEAD = (
    "<|im_start|>system\n"
    "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
    'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    "<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n"
    "<Query>: {query}\n<Document>: "
)


def flavor() -> str:
    from .engine_llama import current_settings

    return current_settings()["flavor"]


def find_server() -> Optional[Path]:
    return lr.find_server(flavor())


def gguf_path(*, download: bool = False) -> Optional[Path]:
    """The reranker's GGUF file, or None if it isn't downloaded and ``download`` is off."""
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    revision = pinned_revision(GGUF_REPO)
    try:
        return Path(hf_hub_download(GGUF_REPO, GGUF_FILE, revision=revision, local_files_only=True))
    except LocalEntryNotFoundError:
        if not download:
            return None
    return Path(hf_hub_download(GGUF_REPO, GGUF_FILE, revision=revision))


def download() -> Path:
    lr.ensure_server(flavor(), quiet=True)
    return gguf_path(download=True)  # type: ignore[return-value]


def card() -> Optional[lr.Device]:
    """The graphics card llama.cpp would run this on; None if it sees none or isn't here yet.

    Asks the graphics build also when evsearch runs on the processor.
    """
    server = lr.find_server("vulkan")
    return None if server is None else lr.main_card(lr.list_devices(server))


def graphics_memory_mib() -> Optional[int]:
    """Free memory on the card llama.cpp uses; None if it sees no card."""
    if find_server() is None or flavor() == "cpu":
        return None
    found = card()
    return None if found is None else found.free_mib


class LlamaRerankModel:
    """One ``llama-server`` that scores passages against a query."""

    def __init__(self, server: Path, model: Path, *, gpu: bool, max_tokens: int) -> None:
        self.max_tokens = max_tokens
        self._server = lr.LlamaServer(
            server, model, gpu=gpu, log_name="llama-rerank.log", task_args=_SERVER_ARGS,
        )
        self._server.start()

    @property
    def running(self) -> bool:
        return self._server.running

    def close(self) -> None:
        self._server.stop()

    def _tokens(self, text: str) -> list[int]:
        return self._server.post("/tokenize", {"content": text, "add_special": False, "parse_special": True})["tokens"]

    def score(self, query: str, documents: Sequence[str]) -> list[float]:
        """P("yes") for each passage, in the order given. A long passage is cut to fit."""
        room = self.max_tokens - len(self._tokens(_PROMPT_HEAD.format(query=query)))
        if room <= 0:
            raise ValueError(f"`query` is too long: it leaves no room for a document within {self.max_tokens} tokens.")
        fitted = []
        for document in documents:
            # A token is at least one byte, so a short passage needs no count.
            if len(document.encode("utf-8")) > room:
                tokens = self._tokens(document)
                if len(tokens) > room:
                    document = self._server.post("/detokenize", {"tokens": tokens[:room]})["content"]
            fitted.append(document or " ")
        answer: dict[str, Any] = self._server.post("/v1/rerank", {"query": query, "documents": fitted})
        scores: list[Optional[float]] = [None] * len(fitted)
        for row in answer["results"]:
            scores[row["index"]] = float(row["relevance_score"])
        if any(score is None for score in scores):
            raise RuntimeError("llama-server didn't score every passage")
        return scores  # type: ignore[return-value]
