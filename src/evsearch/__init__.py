"""Public SDK for EmbeddingGemma 2 on Apple Silicon (MLX)."""

import os

# evsearch sends no usage data. The Hugging Face libraries report some unless told not to,
# and they read these when first imported, so this has to come before every other import.
# HF_HUB_DISABLE_TELEMETRY covers huggingface_hub, transformers and hf_xet (the file
# transfer library); HF_XET_TELEMETRY_ENABLED is hf_xet's own switch.
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_XET_TELEMETRY_ENABLED"] = "0"

from .audio_probe import (
    DEFAULT_PROBE_PATH,
    SILENCE_RMS_THRESHOLD,
    AudioLabel,
    AudioLinearProbe,
    AudioProbeResult,
    get_audio_probe,
    trim_silence_and_chunk,
)
from .chunking_v2 import TextChunk, chunk_text
from .engine import (
    DEFAULT_MODEL_ID,
    MODEL_ALIASES,
    MRL_DIMS,
    NATIVE_DIM,
    TASK_PROMPTS,
    EmbeddingEngine,
    ModalityMode,
    MultimodalItem,
    format_text_with_task,
    resolve_model_id,
    truncate_and_normalize,
)
from .mcp_server import EvsearchMCPServer
from .ranking_v2 import HybridSearchHit, search_v2
from .store import DEFAULT_DB_PATH, SearchHit, VectorStore, classify_file, discover_files
from .store_v2 import (
    DEFAULT_DB_V2_PATH,
    ChunkInput,
    ChunkRecord,
    DirectoryRecord,
    FileRecord,
    ScanHit,
    StoreV2,
)
from .text_probe import (
    BAYESIAN_PRIOR_TOKENS,
    DEFAULT_TEXT_LID_PROBE_PATH,
    DEFAULT_TEXT_ROLE_PROBE_PATH,
    TEXT_LID_CLASSES,
    TEXT_ROLE_CLASSES,
    TextLabel,
    TextLinearProbe,
    TextProbeResult,
    apply_social_wrapper_mask,
    bayesian_shrink_probabilities,
    find_social_wrapper_spans,
    get_text_lid_probe,
    get_text_role_probe,
    normalize_text_nfc,
)
from .watch_v2 import WatchConfig, WatchStats, run_watch_slice

__version__ = "0.2.0"

__all__ = [
    "AudioLabel",
    "AudioLinearProbe",
    "AudioProbeResult",
    "BAYESIAN_PRIOR_TOKENS",
    "ChunkInput",
    "ChunkRecord",
    "DEFAULT_DB_PATH",
    "DEFAULT_DB_V2_PATH",
    "DEFAULT_MODEL_ID",
    "DEFAULT_PROBE_PATH",
    "DEFAULT_TEXT_LID_PROBE_PATH",
    "DEFAULT_TEXT_ROLE_PROBE_PATH",
    "MODEL_ALIASES",
    "MRL_DIMS",
    "NATIVE_DIM",
    "SILENCE_RMS_THRESHOLD",
    "TASK_PROMPTS",
    "TEXT_LID_CLASSES",
    "TEXT_ROLE_CLASSES",
    "DirectoryRecord",
    "EvsearchMCPServer",
    "EmbeddingEngine",
    "FileRecord",
    "HybridSearchHit",
    "ModalityMode",
    "MultimodalItem",
    "ScanHit",
    "SearchHit",
    "StoreV2",
    "TextChunk",
    "TextLabel",
    "TextLinearProbe",
    "TextProbeResult",
    "VectorStore",
    "WatchConfig",
    "WatchStats",
    "apply_social_wrapper_mask",
    "bayesian_shrink_probabilities",
    "chunk_text",
    "classify_file",
    "discover_files",
    "find_social_wrapper_spans",
    "format_text_with_task",
    "get_audio_probe",
    "get_text_lid_probe",
    "get_text_role_probe",
    "normalize_text_nfc",
    "resolve_model_id",
    "run_watch_slice",
    "search_v2",
    "trim_silence_and_chunk",
    "truncate_and_normalize",
]
