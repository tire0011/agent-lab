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
# Slot persistence (#1164): SLOT_SAVE=1 (default) passes --slot-save-path so
# the slot KV cache survives restarts; SLOT_SAVE=0 disables it. The directory
# comes from NEXUS_LLAMA_SLOT_DIR; the default is repo-root-relative
# (state/llama_slots/ under the checkout root), matching local_slot_cache.py
# (#1172: a cwd-relative default would point at a different directory when
# started from another cwd, making restores silently miss).

set -euo pipefail

CONF="${NEXUS_LLAMA_CONF:-/etc/agent-lab/llama.env}"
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
MLOCK="0"                 # #987: 1 = --mlock (pin the model in RAM), but only
                          # when the installed llama-server accepts the flag
SLOT_SAVE="${SLOT_SAVE:-1}"             # #1164: 1 = --slot-save-path (persist slot KV cache
                          # across restarts); 0 disables it
# #1172: the default slot directory must match local_slot_cache.py's
# repo-root default (<checkout>/state/llama_slots/), not the caller's cwd.
# The systemd unit sets NEXUS_LLAMA_SLOT_DIR explicitly (see
# setup-llama-systemd.sh); this fallback covers manual starts from the
# checkout, where this script lives in scripts/.
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SLOT_SAVE_DIR="${NEXUS_LLAMA_SLOT_DIR:-$(dirname "$_SCRIPT_DIR")/state/llama_slots}"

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
            MLOCK) MLOCK="$value" ;;
            SLOT_SAVE) [[ "$value" != 0 ]] || SLOT_SAVE=0 ;;
        esac
    done < <(grep -E '^[A-Z_]+=' "$CONF")
fi

server_bin="${LLAMA_SERVER_BIN:-$(command -v llama-server)}"
args=(--model "$MODEL_DIR/$MODEL" --host 127.0.0.1 --port "$PORT"
      --threads "$THREADS" --ctx-size "$CTX" --parallel "$PARALLEL")
if [[ "$SLOT_SAVE" != "0" ]]; then
    # #1164: persist the slot KV cache across restarts so a cold call does not
    # re-read the static prompt prefix. The directory must exist and be
    # writable by the service user; llama-server creates slot files inside it.
    mkdir -p -m 0700 "$SLOT_SAVE_DIR" 2>/dev/null || \
        echo "nexus-llama-start: cannot create $SLOT_SAVE_DIR; starting WITHOUT --slot-save-path (#1164)" >&2
    if [[ -d "$SLOT_SAVE_DIR" && -w "$SLOT_SAVE_DIR" ]]; then
        args+=(--slot-save-path "$SLOT_SAVE_DIR")
    else
        echo "nexus-llama-start: SLOT_SAVE=1 but $SLOT_SAVE_DIR is not writable; starting WITHOUT --slot-save-path (#1164)" >&2
    fi
fi
if [[ "$MLOCK" == "1" ]]; then
    # #987: never crash-loop the service - pass --mlock only when the
    # installed llama-server actually accepts it (checked against its
    # --help output on every start). An unsupported flag would make
    # llama-server exit with "invalid argument: --mlock" on every restart.
    # This also needs LimitMEMLOCK=infinity in the unit drop-in.
    if identity="$(stat -Lc '%d:%i:%s:%y:%z' -- "$server_bin")" &&
       help="$(timeout -k 2s 10s "$server_bin" --help 2>&1)" &&
       grep -qE '^[[:blank:]]*(-[^[:blank:],]+[,[:blank:]]+)*--mlock([[:blank:],=]|$)' <<< "$help" &&
       [[ "$(stat -Lc '%d:%i:%s:%y:%z' -- "$server_bin")" == "$identity" ]]; then
        args+=(--mlock)
    else
        echo "nexus-llama-start: MLOCK=1 but the installed llama-server has no --mlock flag; starting WITHOUT --mlock (#987)" >&2
    fi
fi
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
exec "$server_bin" "${args[@]}"
