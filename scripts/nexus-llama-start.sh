#!/usr/bin/env bash
# nexus-llama-start.sh - ExecStart of llama-server (#673).
# Reads /etc/agent-lab/llama.env (written only by nexus-llama-model, as root)
# as plain KEY=VALUE lines - never sourced - and starts llama-server with it.
#
# Speculative decoding comes in two flavours:
# - DRAFT_MODEL + DRAFT_MAX/DRAFT_MIN: a small draft model (#669)
# - SPEC_TYPE: draftless, e.g. ngram-simple/ngram-mod - no extra model and no
#   extra RAM (#865). SPEC_TYPE wins when both are set. Flag names are
#   build-specific: current llama.cpp builds removed --draft-max/--draft-min
#   in favour of --spec-draft-n-max/--spec-draft-n-min.
#
# SERVER_BIN (#698) picks the server binary itself: the stock llama-server, or
# an own build inside the build directory. An invalid explicit selection fails
# startup so the switch can restore the previous configuration.

set -euo pipefail

CONF="${NEXUS_LLAMA_CONF:-/etc/agent-lab/llama.env}"
BUILD_DIR="${NEXUS_LLAMA_BUILD_DIR:-/var/lib/nexus/llama-build}"
STOCK_BIN="${NEXUS_LLAMA_STOCK_BIN:-/usr/local/bin/llama-server}"
MODEL_DIR="/opt/local-models"
MODEL="qwen2.5-coder-7b-instruct-q4_k_m.gguf"
DRAFT_MODEL=""
DRAFT_MAX="16"
DRAFT_MIN="4"
SPEC_TYPE=""               # #865: empty = off (default)
SPEC_DRAFT_N_MAX="16"
SPEC_DRAFT_N_MIN="4"
SPEC_NGRAM_MOD_N_MIN=""
SPEC_NGRAM_MOD_N_MAX=""
SPEC_NGRAM_MOD_N_MATCH=""
SPEC_NGRAM_SIMPLE_SIZE_N=""
SPEC_NGRAM_SIMPLE_SIZE_M=""
SPEC_NGRAM_SIMPLE_MIN_HITS=""
CTX="8192"
THREADS="2"
PARALLEL="1"
PORT="8080"
SERVER_BIN=""              # #698: empty = stock binary / LLAMA_SERVER_BIN

if [[ -r "$CONF" ]]; then
    while IFS='=' read -r key value; do
        case "$key" in
            MODEL_DIR) MODEL_DIR="$value" ;;
            MODEL) MODEL="$value" ;;
            DRAFT_MODEL) DRAFT_MODEL="$value" ;;
            DRAFT_MAX) DRAFT_MAX="$value" ;;
            DRAFT_MIN) DRAFT_MIN="$value" ;;
            SPEC_TYPE) SPEC_TYPE="$value" ;;
            SPEC_DRAFT_N_MAX) SPEC_DRAFT_N_MAX="$value" ;;
            SPEC_DRAFT_N_MIN) SPEC_DRAFT_N_MIN="$value" ;;
            SPEC_NGRAM_MOD_N_MIN) SPEC_NGRAM_MOD_N_MIN="$value" ;;
            SPEC_NGRAM_MOD_N_MAX) SPEC_NGRAM_MOD_N_MAX="$value" ;;
            SPEC_NGRAM_MOD_N_MATCH) SPEC_NGRAM_MOD_N_MATCH="$value" ;;
            SPEC_NGRAM_SIMPLE_SIZE_N) SPEC_NGRAM_SIMPLE_SIZE_N="$value" ;;
            SPEC_NGRAM_SIMPLE_SIZE_M) SPEC_NGRAM_SIMPLE_SIZE_M="$value" ;;
            SPEC_NGRAM_SIMPLE_MIN_HITS) SPEC_NGRAM_SIMPLE_MIN_HITS="$value" ;;
            CTX) CTX="$value" ;;
            THREADS) THREADS="$value" ;;
            PARALLEL) PARALLEL="$value" ;;
            PORT) PORT="$value" ;;
            SERVER_BIN) SERVER_BIN="$value" ;;
        esac
    done < <(grep -E '^[A-Z_]+=' "$CONF")
fi

args=(--model "$MODEL_DIR/$MODEL" --host 127.0.0.1 --port "$PORT"
      --threads "$THREADS" --ctx-size "$CTX" --parallel "$PARALLEL")
if [[ -n "$SPEC_TYPE" ]]; then
    # Draftless speculative decoding (#865): n-gram modes need no draft model
    # and no extra RAM. Unset SPEC_NGRAM_* keys are left to llama-server's own
    # defaults.
    args+=(--spec-type "$SPEC_TYPE"
           --spec-draft-n-max "$SPEC_DRAFT_N_MAX" --spec-draft-n-min "$SPEC_DRAFT_N_MIN")
    if [[ -n "$SPEC_NGRAM_MOD_N_MIN" ]]; then args+=(--spec-ngram-mod-n-min "$SPEC_NGRAM_MOD_N_MIN"); fi
    if [[ -n "$SPEC_NGRAM_MOD_N_MAX" ]]; then args+=(--spec-ngram-mod-n-max "$SPEC_NGRAM_MOD_N_MAX"); fi
    if [[ -n "$SPEC_NGRAM_MOD_N_MATCH" ]]; then args+=(--spec-ngram-mod-n-match "$SPEC_NGRAM_MOD_N_MATCH"); fi
    if [[ -n "$SPEC_NGRAM_SIMPLE_SIZE_N" ]]; then args+=(--spec-ngram-simple-size-n "$SPEC_NGRAM_SIMPLE_SIZE_N"); fi
    if [[ -n "$SPEC_NGRAM_SIMPLE_SIZE_M" ]]; then args+=(--spec-ngram-simple-size-m "$SPEC_NGRAM_SIMPLE_SIZE_M"); fi
    if [[ -n "$SPEC_NGRAM_SIMPLE_MIN_HITS" ]]; then args+=(--spec-ngram-simple-min-hits "$SPEC_NGRAM_SIMPLE_MIN_HITS"); fi
    # A draft file is only meaningful for draft-* spec types.
    if [[ -n "$DRAFT_MODEL" ]]; then
        if [[ "$SPEC_TYPE" == draft* && -f "$MODEL_DIR/$DRAFT_MODEL" ]]; then
            args+=(--model-draft "$MODEL_DIR/$DRAFT_MODEL")
        else
            echo "nexus-llama-start: SPEC_TYPE=$SPEC_TYPE set, ignoring DRAFT_MODEL=$DRAFT_MODEL" >&2
        fi
    fi
elif [[ -n "$DRAFT_MODEL" ]]; then
    # Speculative decoding with a draft model (#669): only with a draft file
    # that is really there, so a deleted or not yet downloaded draft model
    # never keeps llama-server down. --draft-max/--draft-min were removed in
    # current builds; the renamed flags are --spec-draft-n-max/--spec-draft-n-min.
    if [[ -f "$MODEL_DIR/$DRAFT_MODEL" ]]; then
        args+=(--model-draft "$MODEL_DIR/$DRAFT_MODEL" --spec-draft-n-max "$DRAFT_MAX" --spec-draft-n-min "$DRAFT_MIN")
    else
        echo "nexus-llama-start: draft model $MODEL_DIR/$DRAFT_MODEL not found, starting without speculative decoding" >&2
    fi
fi
# Keep the environment default when no explicit selection was made.
if [[ -z "$SERVER_BIN" ]]; then
    server_bin="${LLAMA_SERVER_BIN:-$(command -v llama-server)}"
else
    if [[ "$SERVER_BIN" =~ ^/[A-Za-z0-9_./-]{0,255}$ && "$SERVER_BIN" != *..* &&
          -f "$SERVER_BIN" && -x "$SERVER_BIN" ]]; then
        if [[ "$SERVER_BIN" == "$STOCK_BIN" ]]; then
            exec "$SERVER_BIN" "${args[@]}"
        fi
        if [[ "$SERVER_BIN" == "$BUILD_DIR"/* ]] &&
           { exec 8<"$SERVER_BIN"; } &&
           IFS= read -r -d '' resolved < <(readlink -z -- /proc/self/fd/8) &&
           [[ "$resolved" == "$SERVER_BIN" && -f /proc/self/fd/8 && -x /proc/self/fd/8 ]]; then
            # Execute the file we checked even if the build path is changed.
            exec -a "$SERVER_BIN" /proc/self/fd/8 "${args[@]}"
        fi
    fi
    echo "nexus-llama-start: invalid SERVER_BIN=$SERVER_BIN" >&2
    exit 2
fi
exec "$server_bin" "${args[@]}"
