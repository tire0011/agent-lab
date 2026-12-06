#!/usr/bin/env bash
# nexus-llama-model.sh - lets Nexus try other local models (#673). Runs as root
# through one sudoers rule (copied to /usr/local/sbin/nexus-llama-model).
#
#   nexus-llama-model list
#   nexus-llama-model download <hf-owner/repo> <file.gguf>
#   nexus-llama-model switch KEY=VALUE ...   (MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN
#                                             SPEC_TYPE SPEC_DRAFT_N_MAX SPEC_DRAFT_N_MIN
#                                             SPEC_NGRAM_MOD_N_MIN SPEC_NGRAM_MOD_N_MAX SPEC_NGRAM_MOD_N_MATCH
#                                             SPEC_NGRAM_SIMPLE_SIZE_N SPEC_NGRAM_SIMPLE_SIZE_M
#                                             SPEC_NGRAM_SIMPLE_MIN_HITS CTX THREADS PARALLEL PORT
#                                             SERVER_BIN)
#
# SERVER_BIN (#698) selects the llama-server binary itself: empty (default) or
# the stock binary, or an own build inside the build directory only. A switch
# that leaves llama-server unhealthy - including a SERVER_BIN that does not
# start - is rolled back to the previous configuration.
#
# Downloads come only from huggingface.co, only .gguf, within a size limit and
# with disk space to spare. A switch that leaves llama-server unhealthy is
# rolled back to the previous configuration.

set -euo pipefail

CONF="${NEXUS_LLAMA_CONF:-/etc/agent-lab/llama.env}"
MODEL_DIR="${NEXUS_LLAMA_MODEL_DIR:-/opt/local-models}"
# #698: own llama.cpp build lives here (owned by the agent user); SERVER_BIN
# may only point to the stock binary or to a file inside this directory.
BUILD_DIR="${NEXUS_LLAMA_BUILD_DIR:-/var/lib/nexus/llama-build}"
STOCK_BIN="${NEXUS_LLAMA_STOCK_BIN:-/usr/local/bin/llama-server}"
MAX_BYTES="${NEXUS_LLAMA_MAX_BYTES:-6442450944}"   # 6 GiB
SPARE_BYTES="${NEXUS_LLAMA_SPARE_BYTES:-2147483648}" # keep 2 GiB free
HEALTH_WAIT="${NEXUS_LLAMA_HEALTH_WAIT:-180}"
NAME_RE='^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$'
# Keys nexus-llama-start turns into --spec-* flags (#865). Empty SPEC_TYPE = off.
SPEC_KEYS=(SPEC_TYPE SPEC_DRAFT_N_MAX SPEC_DRAFT_N_MIN
           SPEC_NGRAM_MOD_N_MIN SPEC_NGRAM_MOD_N_MAX SPEC_NGRAM_MOD_N_MATCH
           SPEC_NGRAM_SIMPLE_SIZE_N SPEC_NGRAM_SIMPLE_SIZE_M SPEC_NGRAM_SIMPLE_MIN_HITS)
SPEC_TYPES_RE='^(none|draft-simple|draft-eagle3|draft-mtp|draft-dflash|draft-dspark|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod|ngram-cache)(,(none|draft-simple|draft-eagle3|draft-mtp|draft-dflash|draft-dspark|ngram-simple|ngram-map-k|ngram-map-k4v|ngram-mod|ngram-cache))*$'

log() { logger -t nexus-llama-model "$*" 2>/dev/null || true; }
die() { echo "refused: $*" >&2; exit 2; }

check_spec_type() {
    # empty is allowed (off); otherwise a comma-separated list of known types
    [[ -z "$1" || "$1" =~ $SPEC_TYPES_RE ]] || die "SPEC_TYPE must be empty or a comma-separated list of: none draft-simple draft-eagle3 draft-mtp draft-dflash draft-dspark ngram-simple ngram-map-k ngram-map-k4v ngram-mod ngram-cache"
}

check_spec_number() { # key value max
    [[ "$2" =~ ^[0-9]+$ && "$2" -ge 1 && "$2" -le "$3" ]] || die "$1 must be 1-$3"
}

check_server_bin() { # value — empty means the stock binary (#698)
    local value="$1" resolved stock_real build_real
    [[ -z "$value" ]] && return 0
    [[ "$value" == /* && "$value" != *..* ]] || die "SERVER_BIN must be an absolute path without '..'"
    [[ -f "$value" && -x "$value" ]] || die "SERVER_BIN must be an existing executable file: $value"
    # realpath resolves symlinks, so a link inside the build dir cannot
    # smuggle in a binary from outside.
    resolved="$(realpath "$value")"
    stock_real="$(realpath -m "$STOCK_BIN")"
    build_real="$(realpath -m "$BUILD_DIR")"
    [[ "$resolved" == "$stock_real" || "$resolved" == "$build_real"/* ]] \
        || die "SERVER_BIN must be $STOCK_BIN or a binary inside $BUILD_DIR"
}

conf_get() { grep -E "^$1=" "$CONF" 2>/dev/null | tail -1 | cut -d= -f2- || true; }

case "${1:-}" in
list)
    echo "models in $MODEL_DIR:"
    ls -1 "$MODEL_DIR" 2>/dev/null | grep -E '\.gguf$' | sed 's/^/  /' || true
    echo "current configuration:"
    sed 's/^/  /' "$CONF" 2>/dev/null || echo "  (none)"
    ;;
download)
    [[ $# -eq 3 ]] || die "usage: download <owner/repo> <file.gguf>"
    repo="$2"; file="$3"
    [[ "$repo" =~ ^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$ ]] || die "bad repository name"
    [[ "$file" =~ $NAME_RE && "$file" == *.gguf ]] || die "only a plain .gguf file name is allowed"
    url="https://huggingface.co/$repo/resolve/main/$file"
    size="$(curl -fsIL "$url" | tr -d '\r' | awk 'tolower($1)=="content-length:"{n=$2} END{print n+0}')"
    [[ "$size" -gt 0 ]] || { echo "not found: $url" >&2; exit 1; }
    [[ "$size" -le "$MAX_BYTES" ]] || die "file is $size bytes, limit is $MAX_BYTES"
    free="$(df -B1 --output=avail "$MODEL_DIR" | tail -1 | tr -d ' ')"
    [[ "$free" -ge $((size + SPARE_BYTES)) ]] || die "not enough disk space ($free free, need $((size + SPARE_BYTES)))"
    tmp="$MODEL_DIR/.$file.part"
    curl -fL --retry 3 -o "$tmp" "$url"
    chmod 0644 "$tmp"
    mv -f "$tmp" "$MODEL_DIR/$file"
    log "downloaded $repo/$file ($size bytes)"
    echo "downloaded: $file ($size bytes)"
    ;;
switch)
    shift
    [[ $# -ge 1 ]] || die "usage: switch KEY=VALUE ..."
    declare -A new
    for key in MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT SERVER_BIN; do
        new[$key]="$(conf_get "$key")"
    done
    new[MODEL_DIR]="${new[MODEL_DIR]:-$MODEL_DIR}"
    for pair in "$@"; do
        key="${pair%%=*}"; value="${pair#*=}"
        case "$key" in
            MODEL) [[ "$value" =~ $NAME_RE && -f "$MODEL_DIR/$value" ]] || die "MODEL must be a downloaded .gguf in $MODEL_DIR" ;;
            DRAFT_MODEL) [[ -z "$value" || ( "$value" =~ $NAME_RE && -f "$MODEL_DIR/$value" ) ]] || die "DRAFT_MODEL must be empty or a downloaded .gguf" ;;
            DRAFT_MAX) [[ "$value" =~ ^[0-9]+$ && "$value" -ge 1 && "$value" -le 64 ]] || die "DRAFT_MAX must be 1-64" ;;
            DRAFT_MIN) [[ "$value" =~ ^[0-9]+$ && "$value" -le 64 ]] || die "DRAFT_MIN must be 0-64" ;;
            SPEC_TYPE) check_spec_type "$value" ;;
            SPEC_DRAFT_N_MAX) check_spec_number "$key" "$value" 64 ;;
            SPEC_DRAFT_N_MIN) check_spec_number "$key" "$value" 64 ;;
            SPEC_NGRAM_MOD_N_MIN|SPEC_NGRAM_MOD_N_MAX|SPEC_NGRAM_MOD_N_MATCH) check_spec_number "$key" "$value" 512 ;;
            SPEC_NGRAM_SIMPLE_SIZE_N|SPEC_NGRAM_SIMPLE_SIZE_M|SPEC_NGRAM_SIMPLE_MIN_HITS) check_spec_number "$key" "$value" 512 ;;
            CTX) [[ "$value" =~ ^[0-9]+$ && "$value" -ge 512 && "$value" -le 65536 ]] || die "CTX must be 512-65536" ;;
            THREADS) [[ "$value" =~ ^[0-9]+$ && "$value" -ge 1 && "$value" -le "$(nproc)" ]] || die "THREADS must be 1-$(nproc)" ;;
            PARALLEL) [[ "$value" =~ ^[0-9]+$ && "$value" -ge 1 && "$value" -le 4 ]] || die "PARALLEL must be 1-4" ;;
            SERVER_BIN) check_server_bin "$value" ;;
            *) die "unknown key $key" ;;
        esac
        new[$key]="$value"
    done
    backup="$CONF.previous"
    [[ -f "$CONF" ]] && cp -p "$CONF" "$backup"
    tmpconf="$(mktemp)"
    for key in MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT SERVER_BIN; do
        [[ -n "${new[$key]}" ]] && echo "$key=${new[$key]}"
    done > "$tmpconf"
    install -m 0644 "$tmpconf" "$CONF"; rm -f "$tmpconf"
    port="${new[PORT]:-8080}"
    systemctl restart llama-server
    for _ in $(seq 1 "$HEALTH_WAIT"); do
        if curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            log "switched: $*"
            echo "switched: $*"
            exit 0
        fi
        sleep 1
    done
    if [[ -f "$backup" ]]; then
        cp -p "$backup" "$CONF"
        systemctl restart llama-server
    fi
    log "switch rolled back, llama-server not healthy: $*"
    echo "rolled back: llama-server did not become healthy with: $*" >&2
    exit 4
    ;;
*)
    die "usage: list | download <owner/repo> <file.gguf> | switch KEY=VALUE ..."
    ;;
esac
