"""Drive a compiled engine as the search window and a new user would.

    python packaging/smoke_test.py path/to/engine/evsearch

It downloads the model, so it needs the network. The Python that runs it needs Pillow, to make
the test pictures. Everything goes into a new folder under your home folder, because Watch skips
temporary folders; set the folder with EVSEARCH_SMOKE_DIR.
"""

from __future__ import annotations

import json
import math
import os
import struct
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

PORT = 8174


def make_files(notes: Path) -> None:
    notes.mkdir(parents=True)
    (notes / "budget.txt").write_text("The quarterly budget review moved to Thursday afternoon.\n")
    (notes / "garden.md").write_text("# Garden\nRemember to water the tomato plants on the balcony.\n")
    picture = Image.new("RGB", (900, 300), "white")
    ImageDraw.Draw(picture).text((40, 100), "INVOICE TOTAL 4521", fill="black", font=ImageFont.load_default(size=70))
    picture.save(notes / "invoice.png")
    picture.save(notes / "scan.pdf")


def make_sound(path: Path) -> None:
    with wave.open(str(path), "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(16000)
        out.writeframes(b"".join(struct.pack("<h", int(8000 * math.sin(i / 8))) for i in range(48000)))


def main() -> int:
    engine = str(Path(sys.argv[1]).resolve())
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    work = Path(os.environ.get("EVSEARCH_SMOKE_DIR") or Path.home() / "evsearch-smoke")
    make_files(work / "notes")
    make_sound(work / "tone.wav")
    env = {**os.environ, "EVSEARCH_DATA_DIR": str(work / "data"), "PYTHONUTF8": "1"}
    state = ["--db", str(work / "index.db"), "--state-dir", str(work / "state")]

    def run(*args: str, expect: str = "") -> None:
        print("+ evsearch", *args, flush=True)
        done = subprocess.run([engine, *args], env=env, cwd=work, capture_output=True, text=True,
                              encoding="utf-8", errors="replace", timeout=1200)
        output = done.stdout + done.stderr
        if done.returncode != 0 or expect not in output:
            print(output[-4000:])
            raise SystemExit(f"evsearch {args[0]} failed (exit code {done.returncode})")

    run("--help")
    run("pull")
    run("embed", "--summary", "--audio", str(work / "tone.wav"))
    run("watch", str(work / "notes"), *state, "--on-battery", "--max-minutes", "10")
    search = ["search", "--db", str(work / "index.db"), "--min-z", "0"]
    run(*search, "-k", "1", "when is the money meeting", expect="budget.txt")
    if sys.platform != "darwin":
        # The picture is only found by its words if reading text in pictures works.
        run(*search, "-k", "3", "INVOICE 4521", expect="invoice.png")
        # The runtime check starts the engine again to measure llama.cpp.
        run("tune", "--json", expect='"runtime"')

    # The server, and a Watch run started by it (which starts the engine again).
    with open(work / "serve.log", "wb") as log:
        server = subprocess.Popen([engine, "serve", "--port", str(PORT), *state], env=env, cwd=work,
                                  stdout=log, stderr=log)
        try:
            check_server(server)
        except BaseException:
            print((work / "serve.log").read_text(errors="replace")[-4000:])
            raise
        finally:
            server.kill()
            server.wait()
    print("The compiled engine works.")
    return 0


def call(path: str, body: dict | None = None) -> dict:
    request = urllib.request.Request(
        f"http://127.0.0.1:{PORT}{path}", data=None if body is None else json.dumps(body).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.load(response)


def check_server(server: subprocess.Popen) -> None:
    deadline = time.monotonic() + 120
    while True:
        try:
            call("/health")
            break
        except OSError:
            if server.poll() is not None or time.monotonic() > deadline:
                raise
            time.sleep(0.2)
    assert call("/v1/embeddings", {"input": "hello", "model": "google/embeddinggemma-2"})["data"]
    call("/v1/watch/run", {"dry_run": True})
    while (job := call("/v1/watch/run")["job"])["state"] in ("running", "waiting"):
        if time.monotonic() > deadline + 600:
            raise SystemExit("The Watch run started by the server didn't finish.")
        time.sleep(0.5)
    if job.get("exit_code") != 0:
        raise SystemExit(f"The Watch run started by the server failed: {job}")


if __name__ == "__main__":
    raise SystemExit(main())
