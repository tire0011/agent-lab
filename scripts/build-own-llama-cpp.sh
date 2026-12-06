#!/usr/bin/env bash
# build-own-llama-cpp.sh - build an own llama-server binary tuned for this VM (#698).
#
#   bash scripts/build-own-llama-cpp.sh check                 # disk + build status only
#   LLAMA_CPP_TAG=<pinned-release-tag> bash scripts/build-own-llama-cpp.sh   # clone + build
#
# The build runs as the agent user - no sudo, no root-owned files. It clones a
# pinned llama.cpp release tag into /var/lib/nexus/llama-build and compiles
# CPU-only with -march=native (GGML_NATIVE=ON) and OpenBLAS, matching this VM's
# CPU. Build dependencies (build-essential, cmake, git, pkg-config,
# libopenblas-dev) are installed separately through the install_tool operation.
#
# The same disk rule as nexus-llama-model applies to the build: it refuses to
# start below 12 GiB free on the build filesystem. On 2 vCPU the build takes a
# long time, so only run it while no experiment is active (llama_model_switch
# is refused during an experiment anyway).
#
# After a successful build, switch with:
#   llama_model_switch server_bin=/var/lib/nexus/llama-build/build/bin/llama-server
# and measure against the stock binary (scripts/bench_local_speed.py, hunk
# replay, scripts/local_model_bakeoff.py). Roll back with:
#   llama_model_switch server_bin=

set -euo pipefail

BUILD_ROOT="${NEXUS_LLAMA_BUILD_DIR:-/var/lib/nexus/llama-build}"
SRC_DIR="$BUILD_ROOT/src"
BUILD_DIR="$BUILD_ROOT/build"
SERVER_BIN_PATH="$BUILD_DIR/bin/llama-server"
REPO_URL="${LLAMA_CPP_REPO:-https://github.com/ggml-org/llama.cpp.git}"
# Same disk floor as the nexus-llama-model guardrails: 12 GiB free (#698).
MIN_FREE_BYTES="${NEXUS_LLAMA_BUILD_MIN_FREE_BYTES:-12884901888}"
TAG_FILE="$BUILD_ROOT/llama-cpp-tag"
TAG_RE='^[A-Za-z0-9][A-Za-z0-9_.-]{0,60}$'

log() { echo "[build-own-llama-cpp] $*"; }
die() { echo "refused: $*" >&2; exit 2; }

free_bytes() { # nearest existing ancestor of $BUILD_ROOT
    local probe="$BUILD_ROOT"
    while [[ ! -e "$probe" ]]; do probe="$(dirname "$probe")"; done
    df -B1 --output=avail "$probe" | tail -1 | tr -d ' '
}

check_disk() {
    local free
    free="$(free_bytes)"
    [[ "$free" -ge "$MIN_FREE_BYTES" ]] \
        || die "not enough disk space for the build ($free free, need $MIN_FREE_BYTES)"
    echo "free_bytes=$free min_free_bytes=$MIN_FREE_BYTES"
}

case "${1:-build}" in
check)
    echo "build_root=$BUILD_ROOT"
    check_disk
    if [[ -f "$TAG_FILE" ]]; then echo "tag=$(cat "$TAG_FILE")"; else echo "tag=(none)"; fi
    if [[ -x "$SERVER_BIN_PATH" ]]; then
        echo "binary=present path=$SERVER_BIN_PATH"
        "$SERVER_BIN_PATH" --version 2>&1 | head -1 || true
    else
        echo "binary=missing path=$SERVER_BIN_PATH"
    fi
    ;;
build)
    tag="${LLAMA_CPP_TAG:-}"
    [[ "$tag" =~ $TAG_RE ]] || die "set LLAMA_CPP_TAG to a pinned llama.cpp release tag (e.g. b6123)"
    [[ "$(id -un)" != "root" ]] || die "run as the agent user, not root - the build dir must stay agent-owned"
    for tool in git cmake; do
        command -v "$tool" >/dev/null 2>&1 || die "$tool not found - install build dependencies via install_tool first"
    done
    pkg-config --exists openblas 2>/dev/null || ls /usr/lib/*/libopenblas* /usr/lib/libopenblas* >/dev/null 2>&1 \
        || die "OpenBLAS not found - install libopenblas-dev via install_tool first"
    check_disk
    mkdir -p "$BUILD_ROOT"
    if [[ -d "$SRC_DIR/.git" ]]; then
        log "updating existing checkout in $SRC_DIR to tag $tag"
        git -C "$SRC_DIR" fetch --depth=1 origin "$tag"
        git -C "$SRC_DIR" checkout -q "$tag"
    else
        log "cloning $REPO_URL tag $tag into $SRC_DIR"
        git clone --depth=1 --branch "$tag" "$REPO_URL" "$SRC_DIR"
    fi
    echo "$tag" > "$TAG_FILE"
    log "configuring (GGML_NATIVE=ON = -march=native, OpenBLAS, CPU-only)"
    cmake -S "$SRC_DIR" -B "$BUILD_DIR" \
        -DGGML_NATIVE=ON \
        -DGGML_BLAS=ON -DGGML_BLAS_VENDOR=OpenBLAS \
        -DGGML_CUDA=OFF -DGGML_METAL=OFF -DGGML_VULKAN=OFF \
        -DLLAMA_BUILD_SERVER=ON -DLLAMA_CURL=OFF \
        -DCMAKE_BUILD_TYPE=Release
    log "building llama-server with $(nproc) jobs - this takes a long time on 2 vCPU"
    cmake --build "$BUILD_DIR" --config Release -j "$(nproc)" --target llama-server
    [[ -x "$SERVER_BIN_PATH" ]] || die "build finished but $SERVER_BIN_PATH is missing"
    log "built $SERVER_BIN_PATH"
    "$SERVER_BIN_PATH" --version 2>&1 | head -1 || true
    log "next: llama_model_switch server_bin=$SERVER_BIN_PATH, then bench; rollback: llama_model_switch server_bin="
    ;;
*)
    die "usage: build-own-llama-cpp.sh [check | build]   (build needs LLAMA_CPP_TAG)"
    ;;
esac
