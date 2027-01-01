"""Backend-neutral pieces of the EmbeddingGemma 2 engine (no MLX or PyTorch imports)."""

from __future__ import annotations

import base64
import io
import os
import platform
import shutil
import subprocess
import sys
import warnings
from dataclasses import dataclass, field
from importlib.util import find_spec
from pathlib import Path
from typing import Any, Literal, Optional, Union

import numpy as np
from PIL import Image

Backend = Literal["mlx", "torch", "llama"]
_BACKENDS = ("mlx", "torch", "llama")
_FFMPEG_INSTALL_HINT = (
    "winget install Gyan.FFmpeg" if sys.platform == "win32"
    else "brew install ffmpeg" if sys.platform == "darwin" else "your package manager, e.g. apt install ffmpeg"
)


def _available(module: str) -> bool:
    try:
        return find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _llama_supported() -> bool:
    from .llama_runtime import platform_key

    return platform_key() is not None


def select_backend(env: Optional[str] = None) -> Backend:
    """Pick the inference backend without importing it.

    ``EVSEARCH_BACKEND`` (``mlx``, ``torch`` or ``llama``) wins. Apple Silicon uses MLX
    when installed. Elsewhere the runtime that ``evsearch tune`` saved in
    ``runtime.json`` is used; with no saved choice, PyTorch if it is installed, else
    llama.cpp, which downloads itself on first use.
    """
    choice = (os.environ.get("EVSEARCH_BACKEND", "") if env is None else env).strip().lower()
    if choice in _BACKENDS:
        return choice  # type: ignore[return-value]
    if choice:
        raise ValueError(f"EVSEARCH_BACKEND must be 'mlx', 'torch' or 'llama', got {choice!r}")
    apple_silicon = sys.platform == "darwin" and platform.machine() == "arm64"
    if apple_silicon and _available("mlx"):
        return "mlx"
    from .runtime_pick import load_choice, load_pick

    picked = load_pick()
    if picked == "torch" and _available("torch"):
        return "torch"
    if picked in ("llama-gpu", "llama-cpu") and _llama_supported():
        return "llama"
    saved = (load_choice() or {}).get("runtime")
    if saved == "torch" and _available("torch"):
        return "torch"
    if saved == "llama" and _llama_supported():
        return "llama"
    if _available("torch"):
        return "torch"
    if _llama_supported():
        return "llama"
    if _available("mlx"):
        return "mlx"
    raise ImportError(
        "No inference backend found for this computer. Run the evsearch installer again to add PyTorch."
    )


BACKEND = select_backend()
MLX_DEFAULT_MODEL_ID = "mlx-community/embeddinggemma-2-8bit"
TORCH_DEFAULT_MODEL_ID = "google/embeddinggemma-2"
DEFAULT_MODEL_ID = os.environ.get(
    "EVSEARCH_MODEL", MLX_DEFAULT_MODEL_ID if BACKEND == "mlx" else TORCH_DEFAULT_MODEL_ID,
)
NATIVE_DIM = 768
MRL_DIMS = (128, 256, 512, 768)
VALID_SOFT_TOKENS = (70, 140, 280, 560, 1120)
# Vision tokens per still image when the caller doesn't ask for a budget (Google's processor
# default is 280). On 1,000 Flickr30k photos on an RTX 2060 SUPER with llama.cpp, 140 indexed
# about 50% faster and put the matching photo first for 925 captions instead of 930.
DEFAULT_IMAGE_SOFT_TOKENS = 140
_VISION_PATCH = 16
_VISION_POOL = 3
AUDIO_SAMPLE_RATE = 16000

MODEL_ALIASES: dict[str, str] = {
    "8bit": "mlx-community/embeddinggemma-2-8bit",
    "bf16": "mlx-community/embeddinggemma-2-bf16",
    "6bit": "mlx-community/embeddinggemma-2-6bit",
    "5bit": "mlx-community/embeddinggemma-2-5bit",
    "4bit": "mlx-community/embeddinggemma-2-4bit",
    "mxfp8": "mlx-community/embeddinggemma-2-mxfp8",
    "google": "google/embeddinggemma-2",
}

ModalityMode = Literal["text_probe_only", "text", "vision", "audio_only", "audio", "all"]

# Official EmbeddingGemma 2 task prefixes (from config_sentence_transformers.json)
TASK_PROMPTS: dict[str, str] = {
    "SearchQuery": "task: search result | query: ",
    "Document": "title: none | text: ",
    "CodeRetrieval": "task: code retrieval | query: ",
    "QuestionAnswering": "task: question answering | query: ",
    "FactChecking": "task: fact checking | query: ",
    "Classification": "task: classification | query: ",
    "Clustering": "task: clustering | query: ",
    "SentenceSimilarity": "task: sentence similarity | query: ",
    "Retrieval-query": "task: search result | query: ",
    "Retrieval-document": "title: none | text: ",
    "BitextMining": "task: search result | query: ",
    "Reranking": "task: search result | query: ",
    "STS": "task: sentence similarity | query: ",
}

_TASK_ALIASES: dict[str, Optional[str]] = {
    "none": None,
    "raw": None,
    "query": "SearchQuery",
    "search": "SearchQuery",
    "searchquery": "SearchQuery",
    "retrieval": "SearchQuery",
    "retrieval-query": "SearchQuery",
    "doc": "Document",
    "document": "Document",
    "passage": "Document",
    "retrieval-document": "Document",
    "code": "CodeRetrieval",
    "coderetrieval": "CodeRetrieval",
    "qa": "QuestionAnswering",
    "questionanswering": "QuestionAnswering",
    "fact": "FactChecking",
    "factchecking": "FactChecking",
    "classify": "Classification",
    "classification": "Classification",
    "cluster": "Clustering",
    "clustering": "Clustering",
    "similarity": "SentenceSimilarity",
    "sts": "SentenceSimilarity",
    "sentencesimilarity": "SentenceSimilarity",
    "rerank": "Reranking",
    "reranking": "Reranking",
}

_FFMPEG_AUDIO_EXTS = {".m4a", ".aac", ".opus", ".mp4", ".mov", ".mkv", ".webm", ".aiff", ".wma"}


if BACKEND in ("torch", "llama"):
    # The PyTorch backend runs Google's original bf16 checkpoint (bf16 on CUDA, float32 on CPU).
    MODEL_ALIASES.update({"bf16": TORCH_DEFAULT_MODEL_ID, "fp32": TORCH_DEFAULT_MODEL_ID,
                          "torch": TORCH_DEFAULT_MODEL_ID})


def resolve_model_id(model_id: Optional[str] = None) -> str:
    """Resolve short aliases like '8bit' or 'bf16' to full Hugging Face repo IDs."""
    raw = (model_id or DEFAULT_MODEL_ID).strip()
    resolved = MODEL_ALIASES.get(raw.lower(), raw)
    if BACKEND in ("torch", "llama") and resolved.lower().startswith("mlx-community/"):
        raise ValueError(
            f"{resolved} is an MLX checkpoint that only runs on Apple Silicon. The PyTorch backend "
            f"(Windows and Linux) uses {TORCH_DEFAULT_MODEL_ID}; pass --model google or omit --model."
        )
    return resolved


def resolve_task_prefix(task: Optional[str]) -> Optional[str]:
    """Resolve a task name or alias into its EmbeddingGemma 2 prefix string."""
    if not task:
        return None
    if task in TASK_PROMPTS:
        return TASK_PROMPTS[task]
    canonical = _TASK_ALIASES.get(task.strip().lower())
    if canonical is None:
        if task.strip().lower() in ("none", "raw"):
            return None
        valid = ", ".join(sorted(TASK_PROMPTS.keys()))
        raise ValueError(f"Unknown task {task!r}. Supported tasks: {valid} (or 'none').")
    return TASK_PROMPTS[canonical]


def format_text_with_task(
    text: str,
    *,
    task: Optional[str] = None,
    title: Optional[str] = None,
) -> str:
    """Apply EmbeddingGemma 2 task instruction prefix without double-prefixing."""
    stripped = text.lstrip()
    if stripped.startswith(("task: ", "title: ")):
        return text
    if title is not None:
        clean_title = title.strip() or "none"
        return f"title: {clean_title} | text: {text}"
    prefix = resolve_task_prefix(task)
    if not prefix:
        return text
    return f"{prefix}{text}"


def truncate_and_normalize(embeddings: np.ndarray, dim: Optional[int] = None) -> np.ndarray:
    """Apply optional Matryoshka dimension truncation and L2 re-normalization in float32."""
    vecs = np.asarray(embeddings, dtype=np.float32)
    single = vecs.ndim == 1
    if single:
        vecs = vecs[None, :]
    if dim is not None:
        if dim < 1 or dim > vecs.shape[-1]:
            raise ValueError(f"dim must be between 1 and {vecs.shape[-1]}, got {dim}.")
        vecs = vecs[:, :dim]
    norms = np.linalg.norm(vecs, axis=-1, keepdims=True)
    vecs = vecs / np.maximum(norms, 1e-12)
    return vecs[0] if single else vecs


def _merge_modes(current: Optional[ModalityMode], needed: ModalityMode) -> ModalityMode:
    if current is None or current == needed:
        return needed
    if current == "all" or needed == "all":
        return "all"
    if current == "text_probe_only":
        return needed
    if needed == "text_probe_only":
        return "audio" if current == "audio_only" else current
    if current == "audio_only" or needed == "audio_only":
        other = needed if current == "audio_only" else current
        return "all" if other == "vision" else "audio"
    if current == "text":
        return needed
    if needed == "text":
        return current
    # current and needed are {"vision", "audio"}
    return "all"


def _mode_satisfies(active: Optional[ModalityMode], needed: ModalityMode) -> bool:
    if active is None:
        return False
    if active == "all":
        return True
    if needed == "audio_only":
        return active in ("audio", "audio_only")
    if needed == "text_probe_only":
        return active != "audio_only"
    if needed == "text":
        return active not in ("audio_only", "text_probe_only")
    return active == needed


def _decode_data_uri(uri: str) -> bytes:
    header, b64 = uri.split(",", 1)
    return base64.b64decode(b64)


# Text files are read up to this many bytes. Past that (multi-gigabyte logs, data dumps) only the start is
# indexed, so one huge file can't take the whole run or its memory.
MAX_TEXT_READ_BYTES = 8 * 1024 * 1024


def _utf16_byte_order(sample: bytes) -> Optional[str]:
    """Spot BOM-less UTF-16 (common for Windows exports): one zero byte in nearly every pair."""
    pairs = len(sample) // 2
    if pairs < 8:
        return None
    even_zeros, odd_zeros = sample[0:pairs * 2:2].count(0), sample[1:pairs * 2:2].count(0)
    if odd_zeros >= 0.6 * pairs and even_zeros <= 0.05 * pairs:
        return "utf-16-le"
    if even_zeros >= 0.6 * pairs and odd_zeros <= 0.05 * pairs:
        return "utf-16-be"
    return None


def decode_text_bytes(data: bytes, *, complete: bool = True) -> str:
    """Decode a text file's bytes, whatever common encoding it was saved in.

    UTF-8 (with or without BOM) first, then UTF-16 (BOM or the zero-byte pattern), and otherwise
    Windows-1252, the usual encoding of older Western-European files (a superset of Latin-1 for text).
    A file that is UTF-8 apart from a few bad bytes stays UTF-8. ``complete=False`` means the data was
    cut at a read limit, so a character split at the end is dropped rather than shown as junk.
    """
    import codecs

    def decode(encoding: str, payload: bytes) -> str:
        return codecs.getincrementaldecoder(encoding)("replace").decode(payload, final=complete)

    if data.startswith(codecs.BOM_UTF8):
        return decode("utf-8", data[len(codecs.BOM_UTF8):])
    if data.startswith(codecs.BOM_UTF16_LE):
        return decode("utf-16-le", data[2:])
    if data.startswith(codecs.BOM_UTF16_BE):
        return decode("utf-16-be", data[2:])
    utf16 = _utf16_byte_order(data[:4096])
    if utf16:
        return decode(utf16, data)
    text = decode("utf-8", data)
    bad = text.count("\ufffd")
    if not bad:
        return text
    good = sum(1 for ch in text if ord(ch) > 127 and ch != "\ufffd")
    if good > bad:
        return text  # Real UTF-8 with a few damaged bytes.
    return decode("cp1252", data)


def read_text_file(path: Union[str, Path], *, limit: Optional[int] = None) -> str:
    """Read a text file in its own encoding, at most ``limit`` bytes of it (see ``decode_text_bytes``).

    Windows and old Mac line endings become ``\\n``, as with ``Path.read_text``.
    """
    if limit is None:
        limit = MAX_TEXT_READ_BYTES
    with open(path, "rb") as fh:
        data = fh.read(limit + 1)
    complete = len(data) <= limit
    text = decode_text_bytes(data[:limit], complete=complete)
    return text.replace("\r\n", "\n").replace("\r", "\n")  # Universal newlines, as text-mode reads did.


class ImageDecodeError(ValueError):
    """An image file that can't be decoded: unknown format, corrupt, truncated, or too large."""


_heif_registered: Optional[bool] = None

# Photos bigger than this are decoded at a reduced size: the model looks at far fewer pixels anyway, and a
# full-size 100+ megapixel decode costs hundreds of megabytes. JPEGs shrink while decoding, so they stay cheap.
LARGE_IMAGE_PIXELS = 40_000_000
LARGE_IMAGE_MAX_SIDE = 4096
# Beyond this an image is treated as a decompression bomb and refused (Pillow's own default refuses ~179 MP,
# which turns down real panoramas and scans).
MAX_DECODE_PIXELS = 400_000_000

# EXIF orientation value -> the transpose that shows the photo upright (same table as ImageOps.exif_transpose).
_EXIF_ORIENTATION = 0x0112
_ORIENTATION_TRANSPOSE = {
    2: Image.Transpose.FLIP_LEFT_RIGHT,
    3: Image.Transpose.ROTATE_180,
    4: Image.Transpose.FLIP_TOP_BOTTOM,
    5: Image.Transpose.TRANSPOSE,
    6: Image.Transpose.ROTATE_270,
    7: Image.Transpose.TRANSVERSE,
    8: Image.Transpose.ROTATE_90,
}


def register_heif() -> bool:
    """Prepare Pillow for real-world photos: HEIC/HEIF (decode only) and large panoramas.

    Safe to call often; True when HEIC support is available.
    """
    global _heif_registered
    if _heif_registered is None:
        # Pillow warns at MAX_IMAGE_PIXELS and refuses at twice that.
        if Image.MAX_IMAGE_PIXELS is not None and Image.MAX_IMAGE_PIXELS < MAX_DECODE_PIXELS // 2:
            Image.MAX_IMAGE_PIXELS = MAX_DECODE_PIXELS // 2
        try:
            import pi_heif

            pi_heif.register_heif_opener()
            _heif_registered = True
        except Exception:  # Missing wheel or broken native library: HEIC just stays unreadable.
            _heif_registered = False
    return _heif_registered


def exif_orientation(image: Image.Image) -> int:
    """The photo's EXIF orientation (1 = upright), or 1 when it has none or it can't be read."""
    try:
        value = int(image.getexif().get(_EXIF_ORIENTATION, 1))
    except Exception:
        return 1
    return value if value in _ORIENTATION_TRANSPOSE else 1


def _decode_rgb(fp: Any, label: str) -> Image.Image:
    register_heif()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", Image.DecompressionBombWarning)  # Size is handled below.
            im = Image.open(fp)
        with im:
            orientation = exif_orientation(im)
            large = im.width * im.height > LARGE_IMAGE_PIXELS
            if large:
                # JPEG decodes straight to 1/2..1/8 size; other formats ignore this and are shrunk below.
                im.draft("RGB", (LARGE_IMAGE_MAX_SIDE, LARGE_IMAGE_MAX_SIDE))
            rgb = im.convert("RGB")
        if large:
            rgb.thumbnail((LARGE_IMAGE_MAX_SIDE, LARGE_IMAGE_MAX_SIDE), Image.Resampling.LANCZOS)
        if orientation != 1:
            rgb = rgb.transpose(_ORIENTATION_TRANSPOSE[orientation])
        return rgb
    except (FileNotFoundError, PermissionError, IsADirectoryError):
        raise  # Not a decoding problem; the caller reports a missing or unreadable path itself.
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError, MemoryError) as exc:
        # OSError covers UnidentifiedImageError and truncated data.
        raise ImageDecodeError(f"Can't read image {label}: {exc}") from exc


def load_image_input(source: Union[str, Path, Image.Image, bytes]) -> Image.Image:
    """Load an image from PIL.Image, local path, data URI, raw bytes, or HTTP URL.

    Raises ``ImageDecodeError`` when the data isn't an image Pillow (with HEIC support) can decode.
    """
    if isinstance(source, Image.Image):
        return source.convert("RGB")
    if isinstance(source, bytes):
        return _decode_rgb(io.BytesIO(source), "from bytes")
    if isinstance(source, Path):
        path = source.expanduser()
        return _decode_rgb(path, path.name)
    s = str(source).strip()
    if s.startswith("data:"):
        return _decode_rgb(io.BytesIO(_decode_data_uri(s)), "from data URI")
    if s.startswith(("http://", "https://")):
        import urllib.request

        with urllib.request.urlopen(s, timeout=30) as resp:
            data = resp.read()
        return _decode_rgb(io.BytesIO(data), s)
    path = Path(s).expanduser()
    return _decode_rgb(path, path.name)


def _decode_audio_ffmpeg(
    source: Union[str, Path, bytes],
    *,
    sr: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """Decode any ffmpeg-supported audio/video container to mono float32 PCM at sr Hz."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError(
            f"ffmpeg is required to decode this audio format (install via `{_FFMPEG_INSTALL_HINT}`)."
        )
    if isinstance(source, bytes):
        cmd = [
            ffmpeg_bin, "-v", "error", "-i", "pipe:0",
            "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
        ]
        proc = subprocess.run(cmd, input=source, capture_output=True, check=False)
    else:
        cmd = [
            ffmpeg_bin, "-v", "error", "-i", str(source),
            "-vn", "-ac", "1", "-ar", str(sr), "-f", "f32le", "pipe:1",
        ]
        proc = subprocess.run(cmd, capture_output=True, check=False)

    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed decoding audio: {err or f'exit code {proc.returncode}'}")
    pcm = np.frombuffer(proc.stdout, dtype=np.float32).copy()
    if pcm.size == 0:
        raise ValueError("Decoded audio contains 0 samples (no audio stream found).")
    return pcm


def load_audio_input(
    source: Union[str, Path, np.ndarray, bytes],
    *,
    sr: int = AUDIO_SAMPLE_RATE,
) -> np.ndarray:
    """Load audio into a 1-D mono float32 NumPy waveform at 16 kHz."""
    if isinstance(source, np.ndarray):
        arr = np.asarray(source, dtype=np.float32)
        if arr.ndim > 1:
            arr = arr.mean(axis=-1)
        return arr
    if isinstance(source, bytes):
        return _decode_audio_ffmpeg(source, sr=sr)

    s = str(source).strip()
    if s.startswith("data:"):
        return _decode_audio_ffmpeg(_decode_data_uri(s), sr=sr)
    if s.startswith(("http://", "https://")):
        return _decode_audio_ffmpeg(s, sr=sr)

    path = Path(s).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {source}")

    if path.suffix.lower() not in _FFMPEG_AUDIO_EXTS:
        try:
            from mlx_vlm.utils import load_audio as mlx_load_audio

            return np.asarray(mlx_load_audio(str(path), sr=sr), dtype=np.float32)
        except Exception:
            pass
        try:
            # Same decoder family mlx-vlm uses, for the PyTorch backend.
            import librosa

            wav, _ = librosa.load(str(path), sr=sr, mono=True)
            return np.asarray(wav, dtype=np.float32)
        except Exception:
            pass
    return _decode_audio_ffmpeg(path, sr=sr)


def has_audio_stream(video_path: Union[str, Path]) -> bool:
    """Return True if video_path has an audio track according to ffprobe."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return False
    proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "a:0",
            "-show_entries", "stream=codec_type", "-of", "csv=p=0",
            str(video_path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    return proc.returncode == 0 and "audio" in proc.stdout



def has_video_stream(path: Union[str, Path]) -> Optional[bool]:
    """Whether a media file has a picture track according to ffprobe; None when ffprobe isn't installed.

    Phones and voice recorders often save sound alone in .mp4/.m4a-style containers.
    """
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return None
    proc = subprocess.run(
        [
            ffprobe, "-v", "error", "-select_streams", "v",
            "-show_entries", "stream=codec_type:stream_disposition=attached_pic", "-of", "csv=p=0",
            str(path),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return None  # Unreadable or unknown: let the normal decoders decide.
    # Cover art in music files shows up as a one-picture "video" stream; it isn't a video.
    return any(line.startswith("video") and not line.endswith(",1") for line in proc.stdout.splitlines())


def missing_audio_tools() -> list[str]:
    """The ffmpeg programs that indexing sound needs but that aren't installed (empty when ready)."""
    return [name for name in ("ffmpeg", "ffprobe") if not shutil.which(name)]


def ffmpeg_install_hint() -> str:
    return _FFMPEG_INSTALL_HINT

@dataclass
class MultimodalItem:
    """A single (possibly interleaved) multimodal embedding request."""

    text: Optional[str] = None
    images: list[Union[str, Path, Image.Image, bytes]] = field(default_factory=list)
    audio: list[Union[str, Path, np.ndarray, bytes]] = field(default_factory=list)
    videos: list[Union[str, Path, bytes]] = field(default_factory=list)
    task: Optional[str] = None
    title: Optional[str] = None
    with_video_audio: bool = False

    def required_mode(self) -> ModalityMode:
        needs_vision = bool(self.images or self.videos)
        needs_audio = bool(self.audio or (self.videos and self.with_video_audio))
        if needs_vision and needs_audio:
            return "all"
        if needs_vision:
            return "vision"
        if needs_audio:
            return "audio"
        return "text"


def hf_hub_cache_dir() -> Path:
    """The Hugging Face hub cache, with the same precedence as ``huggingface_hub``.

    HF_HUB_CACHE (or the older HUGGINGFACE_HUB_CACHE) wins, then HF_HOME/hub, then
    XDG_CACHE_HOME/huggingface/hub, then ~/.cache/huggingface/hub.
    """
    for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        if os.environ.get(name):
            return Path(os.environ[name]).expanduser()
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]).expanduser() / "hub"
    cache_home = Path(os.environ["XDG_CACHE_HOME"]).expanduser() if os.environ.get("XDG_CACHE_HOME") else (
        Path.home() / ".cache"
    )
    return cache_home / "huggingface" / "hub"


# The exact Hugging Face commits evsearch is tested with. A later change to one of these repos,
# a mistake or a hostile one, then reaches nobody until evsearch moves the pin in a release.
# Any other model id loads whatever its repo has now.
MODEL_REVISIONS: dict[str, str] = {
    "ggml-org/embeddinggemma-2-GGUF": "6ea3e3a309d12a4779cfda98b8c19800d2d5da71",
    "google/embeddinggemma-2": "f9972ac22e696a105c482202646979e33e4b5a1e",
    "mlx-community/embeddinggemma-2-8bit": "7505ef2f8ddef45efef6d060865f27989b3c9cec",
    "Yuanbao-Search/Yuanbao-Reranker-0.6B": "67ca28e610fd09986bd572cdf70b880e412a0be3",
    "cross-encoder/ettin-reranker-150m-v1": "025501c4e0f9bbeb4c5b198318e0089ff061cc14",
    "ai-babai/Yuanbao-Reranker-0.6B-GGUF": "12f8509837f165c2536261ef7ed6317acf53de74",
}


def pinned_revision(model_id: str) -> Optional[str]:
    """The commit to download ``model_id`` at, or None to take the repo's newest."""
    return MODEL_REVISIONS.get(model_id)


def model_cache_dir(model_id: str) -> Path:
    """Where the Hugging Face cache keeps ``model_id``."""
    return hf_hub_cache_dir() / ("models--" + model_id.replace("/", "--"))


def cached_model_snapshot(model_id: str) -> Optional[Path]:
    """The cached snapshot for ``model_id`` if its config and weights are present, else None."""
    repo_dir = model_cache_dir(model_id)
    ref_main = repo_dir / "refs" / "main"
    try:
        if (pin := pinned_revision(model_id)) is not None:
            snap = repo_dir / "snapshots" / pin
        elif not ref_main.is_file():
            return None
        else:
            snap = repo_dir / "snapshots" / ref_main.read_text(encoding="utf-8").strip()
        if (snap / "config.json").exists() and any(snap.glob("*.safetensors")):
            return snap
    except OSError:
        return None
    return None


def snapshot_size_bytes(snapshot: Path) -> int:
    """Bytes behind a snapshot's files, following the cache's links to its blobs.

    The hub cache keeps the data in blobs and links to it from the snapshot, or on
    Windows without symlink rights stores the files in the snapshot itself.
    """
    seen: set[tuple[int, int]] = set()
    total = 0
    for path in snapshot.rglob("*"):
        try:
            st = path.stat()  # Follows a link to its blob.
        except OSError:
            continue
        if not path.is_file():
            continue
        ident = (st.st_dev, st.st_ino)
        if st.st_ino and ident in seen:
            continue
        seen.add(ident)
        total += st.st_size
    return total


def vision_image_size(height: int, width: int, max_soft_tokens: int) -> tuple[int, int]:
    """Size (height, width) Google's Gemma 4 image processor resizes a picture to for a token budget.

    Same rule as ``get_aspect_ratio_preserving_size`` in transformers and mlx-vlm (16-pixel patches,
    3x3 pooling): the largest aspect-preserving size within the budget, both sides a multiple of 48.
    Kept here so the llama.cpp runtime can size pictures without torch.
    """
    side = _VISION_POOL * _VISION_PATCH
    max_patches = max_soft_tokens * _VISION_POOL**2
    factor = (max_patches * _VISION_PATCH**2 / (height * width)) ** 0.5
    th = int(factor * height // side) * side
    tw = int(factor * width // side) * side
    longest = max_soft_tokens * side
    if th == 0 and tw == 0:
        raise ValueError(f"cannot size a {width}x{height} picture for {max_soft_tokens} tokens")
    if th == 0:
        th, tw = side, min(int(width // height) * side, longest)
    elif tw == 0:
        tw, th = side, min(int(height // width) * side, longest)
    return th, tw
