# evsearch

Search your own files by what they mean: documents, code, pictures, audio and video. evsearch vectorizes each file with Google's EmbeddingGemma 2 model, keeps them in a SQLite index on your computer, and searches using meaning and keywords.

It runs on macOS with Apple Silicon (using MLX), and on Windows and Linux (using llama.cpp, on any graphics card with Vulkan drivers, or on the CPU). If PyTorch would index much faster on your NVIDIA or AMD card, the installer offers it. Intel Arc and other GPUs are untested.

## What you get

- **A search window** (the launcher): press a shortcut, punch in your search, and check the results. See [Run the search window](#run-the-search-window).
- **Watch**: indexes the folders you choose in short runs, so your system doesn't overheat. Keeps everything up to date.
- **The `evsearch` command**: index, search and embed from the terminal.
- **A local server** for other apps: OpenAI-compatible embeddings, search and reranking over HTTP. See [Use it from other apps](#use-it-from-other-apps).

## Install

One script: it installs [uv](https://docs.astral.sh/uv/) if you don't have it, installs the `evsearch` command with the right runtime for your graphics card, puts it on your `PATH`, downloads the model (about 1 GB) and checks that it runs. Then it downloads the search window from the newest [release](https://github.com/Anatidaephobic/evsearch/releases) and opens it, so you can pick your folders on its Get started page.

**Windows** (PowerShell):

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/Anatidaephobic/evsearch/main/install.ps1 | Out-String | iex"
```

**macOS (Apple Silicon) and Linux:**

```bash
curl -LsSf https://raw.githubusercontent.com/Anatidaephobic/evsearch/main/install.sh | sh
```

Then open a new terminal and run `evsearch info`. Run the script again to update evsearch. `uv tool uninstall evsearch` removes it. From a clone, run `.\install.ps1` or `./install.sh` instead, and it installs that copy.

- **Graphics card:** on Windows the script picks CUDA for NVIDIA cards and AMD's ROCm build for Radeon RX 5000 to 9000 cards, and the CPU otherwise. On Linux, uv picks CUDA, ROCm or the CPU from your drivers. `EVSEARCH_GPU=cpu` forces the CPU build. For AMD cards the script doesn't know, set `EVSEARCH_GFX` to the card's gfx target, such as `gfx1012` for an RX 5500 XT.
- **ffmpeg** reads audio files. On Windows the script offers to install it with winget, and on macOS with Homebrew. On Linux it tells you the command.
- **Search window:** on Windows it goes in `%LOCALAPPDATA%\Programs\evsearch` with a Start menu entry. On macOS it goes in `/Applications` (or `~/Applications`). On Linux it goes next to the `evsearch` command with an entry in your app list, and only when you run the script in a desktop session.
- `EVSEARCH_SKIP_MODEL=1` skips the model download, `EVSEARCH_NO_MODIFY_PATH=1` leaves your `PATH` alone, `EVSEARCH_SKIP_LAUNCHER=1` skips the search window and `EVSEARCH_NO_START=1` installs it without opening it.

### Or download the app, without Python

Each [release](https://github.com/Anatidaephobic/evsearch/releases) also has evsearch as a ready-made app: the search window with its engine compiled in, so there's no Python, uv or script to run. It's a download of about 300 to 350 MB.

| System | File | Then |
| --- | --- | --- |
| Windows | `evsearch-windows-x86_64.zip` | Unzip it and open `evsearch-launcher.exe`. |
| macOS (Apple Silicon) | `evsearch-macos-arm64.zip` | Unzip it, move `evsearch.app` to Applications, then open it (see below). |
| Linux | `evsearch-linux-x86_64.tar.gz` | Unpack it and run `evsearch/evsearch-launcher`. |

- The model and, on Windows and Linux, llama.cpp download the first time they're needed.
- Audio and video files need [ffmpeg](https://ffmpeg.org), as with the script.
- It has no PyTorch. If PyTorch would be much faster on your graphics card, use the install script.
- The `evsearch` command is `engine/evsearch` inside the download (on macOS, `evsearch.app/Contents/Resources/engine/evsearch`).
- Keep the app where it is once you turn on background updates, because the scheduled run remembers its path.
- To update, download the new release and replace the folder or app. Your index stays.
- The app isn't signed with a publisher certificate. Windows may warn about an unknown publisher (More info, then Run anyway). macOS may refuse to open it or its engine after a browser download; `xattr -dr com.apple.quarantine /Applications/evsearch.app` removes the download mark that causes it.

### Install by hand

You need Python 3.11 to 3.13, [uv](https://docs.astral.sh/uv/), and ffmpeg for audio and video.

```bash
git clone https://github.com/Anatidaephobic/evsearch.git
cd evsearch
uv sync
uv run evsearch pull    # download the model
uv run evsearch info    # check which backend and device it uses
```

To get a global `evsearch` command instead of `uv run evsearch`, run `uv tool install --editable .`.

- **macOS:** Apple Silicon only. It installs MLX and no PyTorch.
- **Windows and Linux:** this uses llama.cpp and installs no PyTorch. `uv sync --extra torch` adds PyTorch. For a GPU build of PyTorch, use the install script above, which picks CUDA or ROCm for your card.

## Index your files

```bash
evsearch watch ~/Documents/notes --dry-run          # see what would be indexed
evsearch watch ~/Documents/notes --max-minutes 10   # index for up to 10 minutes
evsearch watch --setup                              # print how to run it on a schedule
```

- With no folder given, Watch uses your Documents folder.
- Each run picks up where the last one stopped. Run it again until everything is indexed.
- It skips system folders, installed apps, secrets, caches and files that are only in the cloud. `--include system`, `--include apps`, `--allow PATH` and `--deny PATH` change that.
- By default it stops on battery and when the computer runs hot, and it runs at low priority so your apps stay fast.
- `--setup` prints a plan for a LaunchAgent (macOS), Task Scheduler (Windows) or a systemd timer (Linux). It never installs a scheduled job by itself.

## Search

Use the launcher, or the terminal:

```bash
evsearch search "quarterly revenue"
evsearch search --image reference.jpg
evsearch search "binary search implementation" --scope code
```

With the [rerank model](#rerank-a-shortlist) set up, the text results among the best 20 are read again next to your words and put in a better order.

### Check search quality

`scripts/eval_search.py` indexes a folder into a throwaway index, asks it a list of questions with the [rerank model](#rerank-a-shortlist) off and on, and shows how often the right file came first and in the top 5, and what reranking added in time. From a clone:

```bash
uv run evsearch pull --reranker
uv run python scripts/eval_search.py                 # made-up sample files and questions
uv run python scripts/eval_search.py --files ~/Documents/notes --queries my-questions.jsonl
```

A questions file has one line each, such as `{"query": "why did we delay the release", "want": "meetings/march.md"}`, with the path inside your folder.

## Use your own model or key

In the search window, open **Settings → Advanced → Your own model** and give the address of a server that speaks the OpenAI embeddings API, and the model's name:

- **On your computer:** Ollama (`http://localhost:11434`, such as `nomic-embed-text`) or LM Studio (`http://localhost:1234`).
- **A cloud service:** its address (such as `https://api.openai.com/v1`), the model's name and your API key. **The text of your files and your searches is then sent to that service**, which may charge you for it. The window asks before it sends anything.

Then build the index on the **Folders** page. After that the search window, `evsearch search`, Watch and the MCP server use your model.

- **Text only:** documents, code, PDFs with text and video subtitles are indexed. Pictures, sound and scanned pages aren't, and there are no code or audio tags. Those need the built-in model.
- **Its own index:** each model has a separate index file, because vectors from different models can't be compared. Switching back to the built-in model brings its index back as you left it.
- **Your key** is kept in your computer's password store (Windows Credential Manager, macOS Keychain or the Linux Secret Service), never in a settings file, and is only sent over https, or to a server on your own computer. Switching back to the built-in model removes it.
- `POST /v1/embeddings` and the other model routes still answer with the built-in model, so other apps can't spend your key.

## Use it from other apps

On Windows, the server listens on a private pipe that only your account can open, so other accounts on the PC can't search your files. The search window uses that pipe. To let other apps in, start it with a network port:

```bash
evsearch serve --port 8174
```

Every account on the computer can reach that port, so only do this if that's fine with you. On macOS and Linux, `evsearch serve` listens on `127.0.0.1:8174`, which every account on the computer can reach too.

### Rerank a shortlist

The embedding model is good at finding the right passages and weaker at putting them in order. `POST /v1/rerank` reads your query next to each passage and re-sorts them, on your computer. Once the model is downloaded, search does this on its own.

It needs a graphics card, on Windows or Linux. The Mac (MLX) doesn't have it. Download a model once:

```bash
evsearch pull --reranker          # Yuanbao-Reranker-0.6B: about 0.6 GB with llama.cpp, 1.2 GB with PyTorch
evsearch pull --reranker ettin    # smaller and faster, English only, about 0.6 GB; PyTorch only
```

With the llama.cpp runtime (the usual one), the model runs in a second llama.cpp server, from an 8-bit [GGUF conversion by ai-babai](https://huggingface.co/ai-babai/Yuanbao-Reranker-0.6B-GGUF) pinned to one version. Its prompt differs from the model card's by two line breaks, so its scores are close to PyTorch's but not the same.

After that, the launcher, `evsearch search` and `POST /v1/search` re-sort the text results among their best 20. Pictures, sound and video keep their places, and so does a search for a code or ID. If reranking can't run, you get the first order. Turn it off with the launcher's **Better result order** switch, or for one search with `evsearch search --no-rerank`.

In `POST /v1/search`, `"rerank": false` answers at once in the first order, and `"rerank_available": true` then says that asking again would re-sort. `"reranked": true` marks an answer that was re-sorted, and each result the model placed has a `rerank_score`.

To rerank your own list, send the best 20 or so passages:

```bash
curl -s http://127.0.0.1:8174/v1/rerank -H "Content-Type: application/json" \
  -d '{"query": "how do I reset my password", "documents": ["first passage", "second passage"], "top_n": 5}'
```

```json
{"results": [{"index": 1, "relevance_score": 0.93}, {"index": 0, "relevance_score": 0.02}],
 "model": "Yuanbao-Search/Yuanbao-Reranker-0.6B", "elapsed_ms": 61.0}
```

- `documents` takes up to 1,000 strings. `index` is the passage's position in that list. `results` come best first; leave out `top_n` to get them all.
- Each query and passage pair is cut at 1,024 tokens.
- Yuanbao scores run from 0 to 1. Ettin scores are open-ended numbers; only their order matters.
- Use Ettin with `evsearch serve --rerank-model ettin` or `EVSEARCH_RERANK_MODEL=ettin`.
- The model loads on the first request and unloads when idle or on `POST /v1/unload`.
- If it can't run, the answer says why, and you can keep the order you had: `501` on a Mac (or for Ettin without PyTorch), `503` when the model isn't downloaded, there's no graphics card, or it doesn't fit in memory. Neither a search nor a request to this route downloads anything, and no code from a model's repository runs.
- On the processor it takes many seconds per request, so it only does that if you set `EVSEARCH_RERANK_DEVICE=cpu`.

## Run the search window

The install script installs it. The default shortcut is ⌥⌘Space on macOS and Ctrl+Alt+Space on Windows. The launcher starts `evsearch serve` by itself when it needs it.

**Better result order** (Settings → General, under Search) turns reranking on or off; turning it on the first time downloads the model. Results show at once in their first order, and the text ones can change places a moment later. Setup and Settings name your graphics card and say whether it's worth turning on there: a better order within 3 seconds is "Recommended", within 10 "Works, but slow", and later "Too slow to help". That starts as an estimate from the speed check, and your own searches' times replace it. They also say when the card is too small (search and the reranker need about 3 GB together) or only short of memory for now, when search keeps its first order.

The ready-made builds aren't signed with a publisher certificate. Downloaded by the install script, they open as usual. Downloaded in a browser, Windows SmartScreen may warn about an unknown publisher (More info, then Run anyway), and macOS refuses to open the app until you choose Open Anyway in System Settings → Privacy & Security. The Mac build is signed only ad hoc and isn't notarized, because that needs a paid Apple Developer ID.

Pushing a version tag (`git tag v0.2.0 && git push origin v0.2.0`) publishes the builds as a release. `.github/workflows/release.yml` also builds them on every pull request that changes the launcher.

To build it yourself instead, you need [rustup](https://rustup.rs) and evsearch installed:

```sh
cd launcher
cargo run --release
```

- **Rust:** `launcher/rust-toolchain.toml` pins Rust 1.100, and the first build downloads it for that folder only.
- **macOS:** the Command Line Tools are enough (`xcode-select --install`). The app lives in the menu bar.
- **Windows:** install the "Desktop development with C++" workload of Visual Studio Build Tools. The app lives in the tray.

## Credits

Built on [EmbeddingGemma 2](https://huggingface.co/google/embeddinggemma-2) by Google DeepMind and [MLX / `mlx-vlm`](https://github.com/Blaizzy/mlx-vlm). Ideas from [DigUp](https://github.com/ARahim3/DigUp), [Omni](https://github.com/hanxiao/omni-macos) and [QMD](https://github.com/tobi/qmd).
