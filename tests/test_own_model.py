"""Your own embedding model: the server connection, the key, its index and its routes."""

from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import pytest

from evsearch import cli, own_model, store_v2
from evsearch.store_v2 import StoreV2

WORDS = ("tide", "bread", "engine")


class _FakeServer(BaseHTTPRequestHandler):
    """Stands in for Ollama, LM Studio or a cloud service: one axis per known word."""

    def do_POST(self) -> None:
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.server.seen.append((self.path, self.headers.get("Authorization"), body))
        if self.server.redirect:
            self.send_response(307)
            self.send_header("Location", self.server.redirect)
            self.end_headers()
            return
        if self.server.key and self.headers.get("Authorization") != f"Bearer {self.server.key}":
            self.send_response(401)
            self.end_headers()
            self.wfile.write(json.dumps({"error": {"message": "bad key"}}).encode())
            return
        rows = [
            {"index": i, "embedding": [0.1 + text.lower().count(word) for word in WORDS]}
            for i, text in enumerate(body["input"])
        ]
        payload = json.dumps({"data": rows[::-1]}).encode()  # Order comes from "index".
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        pass


@pytest.fixture
def server():
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _FakeServer)
    httpd.seen, httpd.key, httpd.redirect = [], None, None
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    httpd.url = f"http://127.0.0.1:{httpd.server_address[1]}"
    yield httpd
    httpd.shutdown()
    httpd.server_close()


class _Keyring:
    def __init__(self) -> None:
        self.saved: dict[tuple[str, str], str] = {}

    def set_password(self, service: str, name: str, value: str) -> None:
        self.saved[service, name] = value

    def get_password(self, service: str, name: str):
        return self.saved.get((service, name))

    def delete_password(self, service: str, name: str) -> None:
        del self.saved[service, name]


@pytest.fixture(autouse=True)
def home(tmp_path, monkeypatch):
    """Keep the choice, the key and the default index away from the real ones."""
    monkeypatch.setenv("EVSEARCH_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setattr(store_v2, "DEFAULT_DB_V2_PATH", tmp_path / "data" / "index_v2.db")
    monkeypatch.setattr(cli, "DEFAULT_DB_V2_PATH", tmp_path / "data" / "index_v2.db")
    ring = _Keyring()
    monkeypatch.setattr(own_model, "_keyring", lambda: ring)
    return ring


def test_addresses_are_tidied_and_checked() -> None:
    assert own_model.normalize_base_url("localhost:11434") == "http://localhost:11434/v1"
    assert own_model.normalize_base_url("api.example.com/v1/embeddings") == "https://api.example.com/v1"
    assert own_model.normalize_base_url("http://127.0.0.1:1234/v1/") == "http://127.0.0.1:1234/v1"
    for bad in ("", "ftp://host", "https://me:secret@host", "https://host/v1?key=x"):
        with pytest.raises(own_model.OwnModelError):
            own_model.normalize_base_url(bad)


def test_a_key_needs_https_off_this_computer() -> None:
    with pytest.raises(own_model.OwnModelError, match="https"):
        own_model.connect("http://192.168.1.9:11434", "m", "secret")


def test_connect_and_embed(server) -> None:
    server.key = "secret"
    choice = own_model.connect(server.url, "words", "secret")
    assert choice.dim == len(WORDS) and choice.needs_key
    assert server.seen[0][0] == "/v1/embeddings"
    vectors = own_model.OwnEngine(choice, "secret").embed_texts(["tide tide", "bread", ""], dim=3)
    assert vectors.shape == (3, 3)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert vectors[0].argmax() == 0 and vectors[1].argmax() == 1
    with pytest.raises(own_model.OwnModelError, match="refused the key"):
        own_model.connect(server.url, "words", "wrong")


def test_a_redirect_is_not_followed(server) -> None:
    server.redirect = f"{server.url}/elsewhere"
    with pytest.raises(own_model.OwnModelError, match="another address"):
        own_model.connect(server.url, "words", "secret")
    assert len(server.seen) == 1


def test_each_model_has_its_own_index_and_only_the_picked_one_is_used(server) -> None:
    assert own_model.default_db_path() == store_v2.DEFAULT_DB_V2_PATH
    first = own_model.connect(server.url, "words", None)
    own_model.save_choice(first)
    assert own_model.default_db_path() != store_v2.DEFAULT_DB_V2_PATH
    assert own_model.engine_for(first.model_id).model_id == first.model_id
    second = own_model.connect(server.url, "other", None)
    assert own_model.index_path(second) != own_model.index_path(first)
    own_model.save_choice(second)
    with pytest.raises(own_model.OwnModelError, match="isn't the model picked now"):
        own_model.engine_for(first.model_id)
    own_model.clear_choice()
    assert own_model.default_db_path() == store_v2.DEFAULT_DB_V2_PATH


def test_damaged_settings_are_an_error_not_the_built_in_model() -> None:
    own_model.choice_path().parent.mkdir(parents=True, exist_ok=True)
    own_model.choice_path().write_text("{", encoding="utf-8")
    with pytest.raises(own_model.OwnModelError):
        own_model.load_choice()


def test_each_vector_length_gets_its_own_index() -> None:
    short = own_model.ModelChoice("http://localhost/v1", "m", 3)
    long = own_model.ModelChoice("http://localhost/v1", "m", 4)
    assert own_model.index_path(short) != own_model.index_path(long)


def test_watch_indexes_text_only_and_search_uses_the_same_model(server, tmp_path, capsys) -> None:
    server.key = "secret"
    choice = own_model.connect(server.url, "words", "secret")
    own_model.save_key(choice.base_url, "secret")
    own_model.save_choice(choice)

    docs = tmp_path / "docs"
    docs.mkdir()
    (docs / "harbour.md").write_text("The tide tables say the tide turns at noon today.", encoding="utf-8")
    (docs / "kitchen.md").write_text("Knead the bread dough, then let the bread rise.", encoding="utf-8")
    (docs / "photo.png").write_bytes(b"\x89PNG not read")
    (docs / "memo.wav").write_bytes(b"RIFF not read")

    assert cli.main(["watch", str(docs), "--state-dir", str(tmp_path / "state"), "--max-minutes", "0",
                 "--on-battery", "--priority", "normal", "--json"]) == 0
    capsys.readouterr()
    with StoreV2(own_model.index_path(choice)) as store:
        stats = store.stats()
        names = sorted(row[0].replace("\\", "/").rsplit("/", 1)[-1] for row in
                       store._conn.execute("SELECT path FROM files WHERE kind != 'folder'"))
    assert names == ["harbour.md", "kitchen.md"]
    assert (stats["model_id"], stats["dim"]) == (choice.model_id, 3)
    sent = [text for _, _, body in server.seen for text in body["input"]]
    assert not any("PNG" in text or "RIFF" in text for text in sent)

    assert cli.main(["search", "when is the tide", "--v2", "--json"]) == 0
    found = json.loads(capsys.readouterr().out)
    assert "harbour.md" in json.dumps(found)
    assert server.seen[-1][2]["input"] == ["when is the tide"]  # No built-in model prompt added.


def test_server_routes_switch_models(server, tmp_path, home) -> None:
    fastapi_testclient = pytest.importorskip("fastapi.testclient")
    from evsearch.server import create_app

    app = create_app(allowed_hosts=None, idle_timeout=0, watch_config_path=tmp_path / "watch.json",
                     watch_state_dir=tmp_path / "state")
    with fastapi_testclient.TestClient(app) as client:
        assert client.get("/v1/model").json()["own"] is False
        built_in = app.state.db_path

        refused = client.put("/v1/model", json={"base_url": "api.example.com", "model": "m", "api_key": "secret"})
        assert refused.status_code == 428 and "api.example.com" in refused.json()["detail"]
        assert not server.seen and not home.saved

        server.key = "secret"
        body = {"base_url": server.url, "model": "words", "api_key": "secret"}
        picked = client.put("/v1/model", json=body).json()
        assert picked["own"] and picked["local"] and picked["has_key"]
        assert app.state.db_path != built_in
        assert "secret" not in own_model.choice_path().read_text(encoding="utf-8")
        assert list(home.saved.values()) == ["secret"]
        # An empty key field keeps the saved key for the same address.
        assert client.put("/v1/model", json={**body, "api_key": ""}).status_code == 200

        (tmp_path / "docs").mkdir()
        (tmp_path / "docs" / "harbour.md").write_text("The tide turns at noon by the harbour.", encoding="utf-8")
        assert cli.main(["watch", str(tmp_path / "docs"), "--state-dir", str(tmp_path / "state"), "--max-minutes", "0",
                     "--on-battery", "--priority", "normal", "--json"]) == 0
        found = client.post("/v1/search", json={"query": "tide"}).json()
        assert found["count"] == 1
        assert app.state.engine.is_loaded is False  # The built-in model was never needed.

        assert client.delete("/v1/model").json()["own"] is False
        assert app.state.db_path == built_in and not home.saved
