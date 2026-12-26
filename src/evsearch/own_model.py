"""Use your own embedding model, through any server that speaks the OpenAI embeddings API.

That covers local servers (Ollama, LM Studio) and cloud services with an API key. The choice is
made in the launcher and saved in ``model.json`` in evsearch's data folder. The key is kept in the
computer's password store (Windows Credential Manager, macOS Keychain, or the Linux Secret
Service), filed under the server's address, so it is only ever sent to the address it was typed for.

Each own model gets its own index file next to the built-in one, because vectors from different
models can't be compared. Only text is embedded: pictures, sound, video and the code and audio
tags need the built-in model.
"""

from __future__ import annotations

import hashlib
import ipaddress
import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import urlsplit, urlunsplit

import numpy as np

PREFIX = "own:"
KEY_SERVICE = "evsearch"
BATCH_SIZE = 32
TIMEOUT_SECONDS = 120.0  # A local server may have to load the model first.
RETRIES = 4
_MAX_RETRY_WAIT = 30.0


class OwnModelError(ValueError):
    """Something went wrong with your own model, said in words a person can act on."""


@dataclass(frozen=True)
class ModelChoice:
    base_url: str
    model: str
    dim: int
    needs_key: bool = False

    @property
    def model_id(self) -> str:
        """The identity an index is built with: another model or server means another index."""
        return f"{PREFIX}{self.model}@{self.base_url}"


def is_own(model_id: Optional[str]) -> bool:
    return bool(model_id) and str(model_id).startswith(PREFIX)


# --- the address ----------------------------------------------------------------


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_local(base_url: str) -> bool:
    """Whether the server is on this computer, so nothing leaves it."""
    return _is_loopback((urlsplit(base_url).hostname or "").lower())


def normalize_base_url(raw: str) -> str:
    """``localhost:11434`` and ``.../v1/embeddings`` both become the address ending in ``/v1``."""
    text = (raw or "").strip()
    if not text:
        raise OwnModelError("Give the server's address, such as http://localhost:11434.")
    if "://" not in text:
        probe = urlsplit(f"//{text}")
        scheme = "http" if _is_loopback((probe.hostname or "").lower()) else "https"
        text = f"{scheme}://{text}"
    parts = urlsplit(text)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise OwnModelError(f"That doesn't look like a server address: {raw.strip()}")
    if parts.username or parts.password:
        raise OwnModelError("Put the key in the key field, not in the address.")
    if parts.query or parts.fragment:
        raise OwnModelError("The address can't have a ? or # part.")
    path = parts.path.rstrip("/").removesuffix("/embeddings").rstrip("/")
    return urlunsplit((parts.scheme, parts.netloc.lower(), path or "/v1", "", ""))


# --- the saved choice and its key ---------------------------------------------


def choice_path() -> Path:
    from .llama_runtime import data_dir

    return data_dir() / "model.json"


def load_choice() -> Optional[ModelChoice]:
    """The model picked in the launcher, or None for the built-in one.

    A file that is there but can't be read is an error, not "built-in": carrying on would
    index into the built-in model's index without saying so.
    """
    path = choice_path()
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        data = json.loads(raw)
        choice = ModelChoice(
            str(data["base_url"]), str(data["model"]), int(data["dim"]), bool(data.get("needs_key")),
        )
        if not choice.base_url or not choice.model or choice.dim < 1:
            raise ValueError("incomplete")
    except (KeyError, TypeError, ValueError) as exc:
        raise OwnModelError(f"The model settings at {path} are damaged. Delete the file to start over.") from exc
    return choice


def save_choice(choice: ModelChoice) -> None:
    path = choice_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".tmp")
    partial.write_text(json.dumps({
        "base_url": choice.base_url, "model": choice.model, "dim": choice.dim, "needs_key": choice.needs_key,
    }, indent=2), encoding="utf-8")
    partial.replace(path)


def clear_choice() -> None:
    choice_path().unlink(missing_ok=True)


def _keyring() -> Any:
    try:
        import keyring
    except ImportError as exc:
        raise OwnModelError("Keeping a key needs the `keyring` package. Run the evsearch installer again.") from exc
    return keyring


def save_key(base_url: str, key: str) -> None:
    try:
        _keyring().set_password(KEY_SERVICE, base_url, key)
    except OwnModelError:
        raise
    except Exception as exc:  # Backends raise their own types (no Secret Service, locked keychain, ...).
        raise OwnModelError(f"Couldn't save the key in this computer's password store: {exc}") from exc


def load_key(base_url: str) -> Optional[str]:
    try:
        return _keyring().get_password(KEY_SERVICE, base_url)
    except OwnModelError:
        raise
    except Exception as exc:
        raise OwnModelError(f"Couldn't read the key from this computer's password store: {exc}") from exc


def delete_key(base_url: str) -> None:
    try:
        _keyring().delete_password(KEY_SERVICE, base_url)
    except Exception:  # Nothing saved, or no password store: either way there is no key to keep.
        pass


# --- what the rest of evsearch asks ---------------------------------------------


def default_model_id() -> str:
    from .engine_common import DEFAULT_MODEL_ID

    choice = load_choice()
    return choice.model_id if choice else DEFAULT_MODEL_ID


def index_path(choice: Optional[ModelChoice], base: Optional[Path] = None) -> Path:
    """The index file for a choice. The built-in model keeps the one it always had."""
    from . import store_v2

    base = Path(base or store_v2.DEFAULT_DB_V2_PATH)
    if choice is None:
        return base
    digest = hashlib.sha256(f"{choice.model_id}|{choice.dim}".encode("utf-8")).hexdigest()[:10]
    return base.with_name(f"{base.stem}-{digest}{base.suffix}")


def default_db_path(base: Optional[Path] = None) -> Path:
    """The index for the model picked now."""
    return index_path(load_choice(), base)


def engine_for(model_id: str) -> "OwnEngine":
    """The engine for an index built with your own model.

    Only the model picked now is used: an index left over from an earlier choice must not send
    anything to a server you have since moved away from.
    """
    choice = load_choice()
    if choice is None or choice.model_id != model_id:
        name = model_id.removeprefix(PREFIX)
        raise OwnModelError(
            f"This index was built with {name}, which isn't the model picked now. "
            "Pick it again in the launcher under Settings > Advanced."
        )
    key = None
    if choice.needs_key:
        key = load_key(choice.base_url)
        if not key:
            raise OwnModelError("The key for your model is missing. Enter it again under Settings > Advanced.")
    return OwnEngine(choice, key)


# --- talking to the server ------------------------------------------------------


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would carry the key and your text to an address you didn't pick."""

    def redirect_request(self, *args: Any, **kwargs: Any) -> None:
        return None


def _open(request: urllib.request.Request, base_url: str) -> Any:
    handlers: list[Any] = [_NoRedirect]
    if is_local(base_url):
        handlers.append(urllib.request.ProxyHandler({}))
    return urllib.request.build_opener(*handlers).open(request, timeout=TIMEOUT_SECONDS)


def _error_detail(body: bytes) -> str:
    text = body.decode("utf-8", "replace").strip()
    try:
        error = json.loads(text).get("error")
        text = str(error.get("message") if isinstance(error, dict) else error or text)
    except (ValueError, AttributeError):
        pass
    return " ".join(text.split())[:300]


def _post(base_url: str, key: Optional[str], payload: dict[str, Any]) -> Any:
    headers = {"Content-Type": "application/json", "User-Agent": "evsearch"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(RETRIES + 1):
        request = urllib.request.Request(f"{base_url}/embeddings", data=data, headers=headers, method="POST")
        try:
            with _open(request, base_url) as response:
                return json.loads(response.read())
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 503) and attempt < RETRIES:
                try:
                    wait = float(exc.headers.get("Retry-After", ""))
                except ValueError:
                    wait = 2.0 ** attempt
                time.sleep(min(max(wait, 0.0), _MAX_RETRY_WAIT))
                continue
            detail = _error_detail(exc.read())
            if key:
                detail = detail.replace(key, "(your key)")
            if exc.code in (401, 403):
                raise OwnModelError(f"The server refused the key ({exc.code}). {detail}") from None
            if 300 <= exc.code < 400:
                raise OwnModelError("The server sent evsearch to another address. Enter that address itself.") from None
            raise OwnModelError(f"The model server answered {exc.code}. {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise OwnModelError(f"Couldn't reach the model server at {base_url}: {reason}") from None
        except ValueError as exc:
            raise OwnModelError(f"{base_url} didn't answer like an embeddings server.") from exc
    raise AssertionError("unreachable")


def request_embeddings(base_url: str, model: str, key: Optional[str], texts: Sequence[str]) -> np.ndarray:
    """One batch of texts to unit-length float32 vectors, in the order given."""
    # Servers refuse an empty string; a space stands in for it.
    body = _post(base_url, key, {"model": model, "input": [text or " " for text in texts]})
    try:
        rows = sorted(body["data"], key=lambda row: row.get("index", 0))
        vectors = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
    except (KeyError, TypeError, ValueError, AttributeError) as exc:
        raise OwnModelError(f"{base_url} didn't answer like an embeddings server.") from exc
    if vectors.ndim != 2 or vectors.shape[0] != len(texts) or not vectors.shape[1] or not np.isfinite(vectors).all():
        raise OwnModelError("The model server's answer didn't have one vector for each text.")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    return vectors / np.maximum(norms, 1e-12)


def connect(base_url: str, model: str, key: Optional[str]) -> ModelChoice:
    """Try the server with one short text and return the choice to save, with its vector length."""
    url = normalize_base_url(base_url)
    name = (model or "").strip()
    if not name:
        raise OwnModelError("Give the model's name, such as nomic-embed-text.")
    if key and url.startswith("http://") and not is_local(url):
        raise OwnModelError("A key can only be sent over https, so nobody on the way can read it.")
    vector = request_embeddings(url, name, key, ["hello"])
    return ModelChoice(url, name, int(vector.shape[1]), needs_key=bool(key))


class OwnEngine:
    """The parts of an evsearch engine that text indexing and search use."""

    active_mode = "text"
    last_used_at = 0.0  # Nothing is held in memory here, so there is nothing to unload when idle.
    is_loaded = False

    def __init__(self, choice: ModelChoice, key: Optional[str] = None) -> None:
        self.choice = choice
        self.model_id = choice.model_id
        self._key = key
        # The code, language and audio tags come from the built-in model.
        self.last_text_probes: list[Any] = []
        self.last_audio_probes: list[Any] = []

    def embed_texts(self, texts: Sequence[str], *, dim: Optional[int] = None, **_: Any) -> np.ndarray:
        if dim is not None and dim != self.choice.dim:
            raise OwnModelError(f"{self.choice.model} makes vectors of length {self.choice.dim}, not {dim}.")
        texts = list(texts)
        if not texts:
            return np.empty((0, self.choice.dim), dtype=np.float32)
        batches = [
            request_embeddings(self.choice.base_url, self.choice.model, self._key, texts[start:start + BATCH_SIZE])
            for start in range(0, len(texts), BATCH_SIZE)
        ]
        if any(batch.shape[1] != self.choice.dim for batch in batches):
            raise OwnModelError(
                f"{self.choice.model} now makes vectors of another length. Pick the model again to index afresh."
            )
        return np.vstack(batches)

    def embed_items(self, items: Sequence[Any], *, dim: Optional[int] = None, **_: Any) -> np.ndarray:
        if any(item.images or item.audio or item.videos for item in items):
            raise OwnModelError("Your own model only reads text. Pictures, sound and video need the built-in model.")
        return self.embed_texts([item.text or "" for item in items], dim=dim)

    def unload(self, *, keep_tokenizer: bool = False) -> None:
        pass
