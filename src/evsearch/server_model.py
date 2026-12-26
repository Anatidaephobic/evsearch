"""Picking your own embedding model, for the launcher.

``GET /v1/model`` says which model indexes and searches your text. ``PUT /v1/model`` tries your
server with one short text, keeps the key in the password store and switches to that model's own
index. ``DELETE /v1/model`` goes back to the built-in model and forgets the key. Neither touches
an index: the one you leave stays on disk for when you come back to it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import urlsplit

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, SecretStr

from . import own_model, watch_settings


class ModelRequest(BaseModel):
    base_url: str
    model: str
    api_key: Optional[SecretStr] = None
    # Set once the person has been told that their text leaves this computer.
    allow_remote: bool = False


def _describe(choice: Optional[own_model.ModelChoice]) -> dict[str, Any]:
    if choice is None:
        return {"own": False, "base_url": None, "model": None, "host": None, "local": True, "has_key": False}
    return {
        "own": True,
        "base_url": choice.base_url,
        "model": choice.model,
        "host": urlsplit(choice.base_url).hostname,
        "local": own_model.is_local(choice.base_url),
        "has_key": choice.needs_key,
    }


def build_model_router(
    *,
    switch_index: Callable[[Optional[own_model.ModelChoice]], Path],
    db_path: Callable[[], Path],
    config_path: Callable[[], Path],
    watch_runner: Any,
    busy: Callable[[], Optional[str]],
    background: Any = None,
) -> APIRouter:
    """Model routes. `switch_index` points the server at a choice's index and returns its path."""
    router = APIRouter()
    if background is None:
        from . import background as background_module

        background = background_module

    def refuse_while_busy() -> None:
        report = watch_settings.read_report(db_path())
        if watch_runner.is_running() or (report and report.get("state") == "running"):
            raise HTTPException(status_code=409, detail="Wait for the index update to finish, or stop it, first.")
        if why := busy():
            raise HTTPException(status_code=409, detail=why)

    def switch(choice: Optional[own_model.ModelChoice]) -> dict[str, Any]:
        if watch_runner.is_waiting():
            watch_runner.cancel()  # It would resume with the old model.
        path = switch_index(choice)
        info = _describe(choice)
        # Scheduled updates name their index file, so set them up again for this one.
        try:
            if background.status().get("enabled"):
                background.enable(config_path=config_path(), db_path=path)
        except RuntimeError as exc:
            background.disable()
            info["warning"] = f"Background updates are off now: {exc}"
        return info

    @router.get("/v1/model")
    def get_model() -> dict[str, Any]:
        try:
            return _describe(own_model.load_choice())
        except own_model.OwnModelError as exc:
            # The warning lets the launcher offer the way back to the built-in model.
            return {**_describe(None), "warning": str(exc)}

    @router.put("/v1/model")
    def put_model(req: ModelRequest) -> dict[str, Any]:
        refuse_while_busy()
        key = req.api_key.get_secret_value().strip() if req.api_key else ""
        try:
            old = own_model.load_choice()
            url = own_model.normalize_base_url(req.base_url)
            if not own_model.is_local(url) and not req.allow_remote:
                host = urlsplit(url).hostname
                raise HTTPException(
                    status_code=428,  # The launcher shows this and asks before trying again.
                    detail=f"The text of your files and your searches will be sent to {host}.",
                )
            # An empty key field keeps the key already saved for this same address.
            if not key and old and old.needs_key and old.base_url == url:
                key = own_model.load_key(url) or ""
            choice = own_model.connect(url, req.model, key or None)
            if key:
                own_model.save_key(choice.base_url, key)
            own_model.save_choice(choice)
            if old and old.needs_key and (old.base_url != choice.base_url or not choice.needs_key):
                own_model.delete_key(old.base_url)
            return switch(choice)
        except own_model.OwnModelError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @router.delete("/v1/model")
    def delete_model() -> dict[str, Any]:
        refuse_while_busy()
        try:
            old = own_model.load_choice()
        except own_model.OwnModelError:
            old = None  # A damaged file is exactly what going back should clear.
        own_model.clear_choice()
        if old and old.needs_key:
            own_model.delete_key(old.base_url)
        return switch(None)

    return router
