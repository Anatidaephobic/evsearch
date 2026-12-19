"""EmbeddingGemma 2 engine: picks the MLX or PyTorch backend at import time.

``evsearch.engine`` *is* the selected backend module, so ``from evsearch.engine
import EmbeddingEngine`` and test monkeypatches on this module reach the code
that actually runs.

Selection (see :func:`evsearch.engine_common.select_backend`):

* ``EVSEARCH_BACKEND=mlx`` or ``torch`` forces a backend.
* Apple Silicon macOS with ``mlx-vlm`` installed uses MLX.
* ``EVSEARCH_BACKEND=llama`` forces llama.cpp.
* Elsewhere, the runtime ``evsearch tune`` saved, else PyTorch if installed, else llama.cpp.
"""

from __future__ import annotations

import sys

from .engine_common import BACKEND

if BACKEND == "mlx":
    from . import engine_mlx as _impl
elif BACKEND == "llama":
    from . import engine_llama as _impl
else:
    from . import engine_torch as _impl

sys.modules[__name__] = _impl
