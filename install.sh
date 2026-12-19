#!/bin/sh
# evsearch installer for macOS (Apple Silicon) and Linux.
#
#   curl -LsSf https://raw.githubusercontent.com/Anatidaephobic/evsearch/main/install.sh | sh
#
# or, from a clone:  ./install.sh
#
# It installs uv if needed, installs the `evsearch` command (MLX on Apple Silicon; on Linux,
# llama.cpp), puts it on your PATH, downloads the EmbeddingGemma 2 model and checks that it runs.
# On Linux it then times the model on your graphics card (`evsearch tune`) and offers PyTorch when
# that would be much faster. Run it again at any time to update or repair it.
#
# Settings, as environment variables:
#   EVSEARCH_GPU=auto|cpu      Linux only. Install PyTorch straight away (auto lets uv pick CUDA,
#                             ROCm or CPU from your drivers) instead of llama.cpp first.
#   EVSEARCH_REF=main          branch or tag to install when not run from a clone
#   EVSEARCH_SKIP_MODEL=1      don't download the model now
#   EVSEARCH_NO_MODIFY_PATH=1  don't add the evsearch folder to your PATH
#   EVSEARCH_YES=1             answer yes to every question (installing ffmpeg with Homebrew)

set -eu

REPO="Anatidaephobic/evsearch"
PACKAGE="evsearch"
PYTHON="3.13"
GPU="${EVSEARCH_GPU:-}"
REF="${EVSEARCH_REF:-main}"

say() { printf '\033[36m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[33mwarning:\033[0m %s\n' "$*" >&2; }
fail() { printf '\033[31merror:\033[0m %s\n' "$*" >&2; exit 1; }

ask() {
    [ "${EVSEARCH_YES:-}" = "1" ] && return 0
    # Read from the terminal, since stdin is this script when it's piped from curl.
    [ -r /dev/tty ] || return 1
    printf '%s [Y/n] ' "$1"
    read -r answer < /dev/tty || return 1
    case "$answer" in ""|[Yy]*) return 0 ;; *) return 1 ;; esac
}

OS="$(uname -s)"
ARCH="$(uname -m)"
case "$OS" in
    Darwin)
        [ "$ARCH" = "arm64" ] || fail "On macOS, evsearch needs Apple Silicon (M1 or newer)."
        EXTRA=""
        ;;
    Linux) EXTRA="[linux-ocr]" ;;
    *) fail "Unsupported system: $OS. On Windows, use install.ps1." ;;
esac

# --- uv -------------------------------------------------------------------------------------------

find_uv() {
    if command -v uv >/dev/null 2>&1; then command -v uv; return; fi
    for dir in "$HOME/.local/bin" "$HOME/.cargo/bin"; do
        if [ -x "$dir/uv" ]; then echo "$dir/uv"; return; fi
    done
}

UV="$(find_uv)"
if [ -z "$UV" ]; then
    say "Installing uv, the Python package manager evsearch uses (https://docs.astral.sh/uv/)"
    [ "${EVSEARCH_NO_MODIFY_PATH:-}" = "1" ] && export UV_NO_MODIFY_PATH=1
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    else
        wget -qO- https://astral.sh/uv/install.sh | sh
    fi
    UV="$(find_uv)"
    [ -n "$UV" ] || fail "uv was installed but can't be found. Open a new terminal and run this installer again."
fi
say "Using $("$UV" --version)"

case "$GPU" in
    ""|auto|cpu) ;;
    *) fail "EVSEARCH_GPU must be auto or cpu, not '$GPU'." ;;
esac
if [ "$OS" = "Linux" ]; then
    if [ "$GPU" = "auto" ]; then
        say "Installing PyTorch; uv picks the build (CUDA, ROCm or CPU) from your graphics drivers."
    elif [ "$GPU" = "cpu" ]; then
        say "Installing the CPU version of PyTorch."
    fi
fi

# --- Source ---------------------------------------------------------------------------------------

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT

HERE="$(cd "$(dirname "$0")" 2>/dev/null && pwd || true)"
if [ -n "$HERE" ] && [ -f "$HERE/pyproject.toml" ] && grep -q "name = \"$PACKAGE\"" "$HERE/pyproject.toml"; then
    SOURCE="$HERE"
    say "Installing from this folder: $SOURCE"
else
    say "Downloading evsearch ($REF)"
    mkdir "$TMP/src"
    if command -v curl >/dev/null 2>&1; then
        curl -LsSf "https://github.com/$REPO/archive/$REF.tar.gz" | tar -xz -C "$TMP/src"
    else
        wget -qO- "https://github.com/$REPO/archive/$REF.tar.gz" | tar -xz -C "$TMP/src"
    fi
    SOURCE="$(find "$TMP/src" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
fi

# Pin everything to the versions in uv.lock, the ones CI tests, except PyTorch's CUDA and ROCm
# packages, which come from the index that matches the graphics card.
"$UV" export --frozen --no-hashes --no-emit-project --no-dev --all-extras --no-header --directory "$SOURCE" \
    | grep -E '^[A-Za-z0-9]' | grep -vE '^(triton|nvidia-|cuda-)' > "$TMP/constraints.txt" \
    || fail "Couldn't read uv.lock in $SOURCE"

# --- Install --------------------------------------------------------------------------------------

SOURCE_URL="file://$(printf '%s' "$SOURCE" | sed 's/ /%20/g')"
install_tool() {
    if [ -n "$GPU" ]; then
        "$UV" tool install --force --python "$PYTHON" --torch-backend "$GPU" \
            --constraints "$1" "$PACKAGE$(torch_extra) @ $SOURCE_URL"
    else
        "$UV" tool install --force --python "$PYTHON" --constraints "$1" "$PACKAGE$EXTRA @ $SOURCE_URL"
    fi
}
# The extras with PyTorch added, for Linux.
torch_extra() { [ "$OS" = "Linux" ] && echo "[linux-ocr,torch]" || echo "$EXTRA"; }
install_all() {
    if ! install_tool "$TMP/constraints.txt"; then
        [ "$GPU" = "auto" ] && [ "$OS" = "Linux" ] || fail "uv couldn't install evsearch. See the messages above."
        # The PyTorch index for your card may not have the exact version in uv.lock. Let uv pick one.
        warn "Trying again with the newest PyTorch that your graphics card's index has"
        grep -vE '^(torch|torchvision)==' "$TMP/constraints.txt" > "$TMP/constraints-no-torch.txt" || true
        install_tool "$TMP/constraints-no-torch.txt" || fail "uv couldn't install evsearch. See the messages above."
    fi
}
say "Installing the evsearch command (this can take a few minutes)"
install_all

BIN_DIR="$("$UV" tool dir --bin)"
EVSEARCH="$BIN_DIR/evsearch"

if [ "${EVSEARCH_NO_MODIFY_PATH:-}" != "1" ]; then
    "$UV" tool update-shell || warn "Couldn't add $BIN_DIR to your PATH. Add it yourself."
fi

# --- ffmpeg and other system packages -------------------------------------------------------------

if ! command -v ffmpeg >/dev/null 2>&1; then
    if [ "$OS" = "Darwin" ] && command -v brew >/dev/null 2>&1 \
        && ask "evsearch needs ffmpeg to read audio files. Install it with Homebrew?"; then
        brew install ffmpeg || warn "Homebrew couldn't install ffmpeg. Audio files will be skipped until it's installed."
    elif [ "$OS" = "Darwin" ]; then
        warn "ffmpeg isn't installed, so audio files will be skipped. Install it with: brew install ffmpeg"
    elif command -v apt-get >/dev/null 2>&1; then
        warn "ffmpeg isn't installed, so audio files will be skipped. Install it with: sudo apt install ffmpeg"
    elif command -v dnf >/dev/null 2>&1; then
        warn "ffmpeg isn't installed, so audio files will be skipped. Install it with: sudo dnf install ffmpeg"
    else
        warn "ffmpeg isn't installed, so audio files will be skipped. Install it with your package manager."
    fi
fi

# --- Model and check ------------------------------------------------------------------------------

if [ "${EVSEARCH_SKIP_MODEL:-}" != "1" ]; then
    say "Downloading the EmbeddingGemma 2 model (about 1 GB, only the first time)"
    "$EVSEARCH" pull
    if [ "$OS" = "Linux" ]; then
        say "Checking which runtime is fastest on this computer (about a minute)"
        TUNE="$("$EVSEARCH" tune --json 2>/dev/null || true)"
        GAIN="$(printf '%s' "$TUNE" | "$UV" run --no-project --python "$PYTHON" python -c \
            'import json,sys; o=(json.load(sys.stdin) or {}).get("offer") or {}; print(o.get("gain_percent","") if o.get("pytorch") else "")' \
            2>/dev/null || true)"
        if [ -n "$GAIN" ] && [ -z "$GPU" ] \
            && ask "PyTorch would index your files about $GAIN% faster on this graphics card. Download it (about 5 GB)?"; then
            GPU="auto"
            install_all
            "$EVSEARCH" tune || warn "The runtime check failed. Run evsearch tune yourself to see why."
        fi
    fi
fi

say "Checking the install"
"$EVSEARCH" info 2>/dev/null | grep '"backend"' | sed 's/^ *//' || warn "evsearch info failed. Run it yourself to see why."

echo
say "evsearch is installed."
echo "  Search window: see https://github.com/$REPO#run-the-search-window"
echo "  Index a folder:  evsearch watch ~/Documents --max-minutes 10"
echo "  Search:          evsearch search \"what you're looking for\""
[ "${EVSEARCH_NO_MODIFY_PATH:-}" = "1" ] || echo "  Open a new terminal first, so evsearch is on your PATH."
echo "  Update: run this installer again. Remove: uv tool uninstall $PACKAGE"
