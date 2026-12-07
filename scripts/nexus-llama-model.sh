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
#                                             SPEC_NGRAM_SIMPLE_MIN_HITS CTX THREADS PARALLEL PORT)
#   nexus-llama-model tune KEY=VALUE ...     (MLOCK=0|1 THP=never|madvise|always
#                                             NICE=-5..0 SWAPPINESS=1..60)   (#699)
#
# Downloads come only from huggingface.co, only .gguf, within a size limit and
# with disk space to spare. A switch that leaves llama-server unhealthy is
# rolled back to the previous configuration. tune (#699) is a fixed allowlist
# of reversible OS settings around llama-server: MLOCK adds --mlock via the
# conf, NICE and the memlock limit go into a systemd drop-in, THP and
# SWAPPINESS are sysfs/proc writes. Prior values are preserved and restored
# automatically when llama-server is not healthy afterwards. Nothing outside
# the allowlist is touched; no kernel modules.

set -euo pipefail

CONF="${NEXUS_LLAMA_CONF:-/etc/agent-lab/llama.env}"
MODEL_DIR="${NEXUS_LLAMA_MODEL_DIR:-/opt/local-models}"
MAX_BYTES="${NEXUS_LLAMA_MAX_BYTES:-6442450944}"   # 6 GiB
SPARE_BYTES="${NEXUS_LLAMA_SPARE_BYTES:-2147483648}" # keep 2 GiB free
HEALTH_WAIT="${NEXUS_LLAMA_HEALTH_WAIT:-180}"
# tune (#699): all target paths overridable so tests can run without root.
TUNE_STATE="${NEXUS_LLAMA_TUNE_STATE:-/etc/agent-lab/llama-tune.state}"
DROPIN_DIR="${NEXUS_LLAMA_DROPIN_DIR:-/etc/systemd/system/llama-server.service.d}"
DROPIN="$DROPIN_DIR/10-nexus-tune.conf"
THP_PATH="${NEXUS_LLAMA_THP_PATH:-/sys/kernel/mm/transparent_hugepage/enabled}"
SWAPPINESS_PATH="${NEXUS_LLAMA_SWAPPINESS_PATH:-/proc/sys/vm/swappiness}"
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

conf_get() { grep -E "^$1=" "$CONF" 2>/dev/null | tail -1 | cut -d= -f2- || true; }

# conf_set KEY VALUE - rewrite the conf without KEY, then append KEY=VALUE
# (empty VALUE removes the key). Atomic via install, like switch does.
conf_set() {
    local key="$1" value="$2" tmp
    tmp="$(mktemp)"
    if [[ -f "$CONF" ]]; then grep -vE "^$key=" "$CONF" > "$tmp" || true; fi
    if [[ -n "$value" ]]; then echo "$key=$value" >> "$tmp"; fi
    install -m 0644 "$tmp" "$CONF"
    rm -f "$tmp"
}

# Current OS values for the tune allowlist (#699); empty when unreadable.
thp_current() { sed -n 's/.*\[\([a-z]*\)\].*/\1/p' "$THP_PATH" 2>/dev/null || true; }
swappiness_current() { tr -d '[:space:]' < "$SWAPPINESS_PATH" 2>/dev/null || true; }
nice_current() {
    local v
    v="$(systemctl show llama-server --property=Nice --value 2>/dev/null | tail -1 | tr -d '[:space:]')" || v=""
    if [[ -z "$v" ]]; then v=0; fi
    echo "$v"
}

# apply_dropin NICE MLOCK - write the systemd drop-in carrying the CPU
# priority and, for --mlock, the memlock limit llama-server needs to actually
# lock the model. A drop-in with no settings is removed again.
apply_dropin() {
    local nice="$1" mlock="$2" tmp
    tmp="$(mktemp)"
    echo "[Service]" > "$tmp"
    # Nice=0 is the systemd default; writing it would only add noise.
    if [[ -n "$nice" && "$nice" != "0" ]]; then echo "Nice=$nice" >> "$tmp"; fi
    if [[ "$mlock" == "1" ]]; then echo "LimitMEMLOCK=infinity" >> "$tmp"; fi
    if [[ "$(wc -l < "$tmp")" -gt 1 ]]; then
        install -d -m 0755 "$DROPIN_DIR"
        install -m 0644 "$tmp" "$DROPIN"
    else
        rm -f "$DROPIN"
    fi
    rm -f "$tmp"
    systemctl daemon-reload 2>/dev/null || true
}

case "${1:-}" in
list)
    echo "models in $MODEL_DIR:"
    ls -1 "$MODEL_DIR" 2>/dev/null | grep -E '\.gguf$' | sed 's/^/  /' || true
    echo "current configuration:"
    sed 's/^/  /' "$CONF" 2>/dev/null || echo "  (none)"
    if [[ -f "$TUNE_STATE" ]]; then
        echo "OS tuning (#699):"
        sed 's/^/  /' "$TUNE_STATE"
    fi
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
    for key in MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT; do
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
            *) die "unknown key $key" ;;
        esac
        new[$key]="$value"
    done
    backup="$CONF.previous"
    [[ -f "$CONF" ]] && cp -p "$CONF" "$backup"
    tmpconf="$(mktemp)"
    for key in MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT; do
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
tune)
    # #699: fixed allowlist of reversible OS settings around llama-server.
    shift
    [[ $# -ge 1 ]] || die "usage: tune KEY=VALUE ...  (MLOCK=0|1 THP=never|madvise|always NICE=-5..0 SWAPPINESS=1..60)"
    declare -A want
    for pair in "$@"; do
        key="${pair%%=*}"; value="${pair#*=}"
        case "$key" in
            MLOCK) [[ "$value" =~ ^[01]$ ]] || die "MLOCK must be 0 or 1" ;;
            THP) [[ "$value" =~ ^(never|madvise|always)$ ]] || die "THP must be never, madvise or always" ;;
            NICE) [[ "$value" =~ ^-?[0-9]+$ && "$value" -ge -5 && "$value" -le 0 ]] || die "NICE must be -5..0" ;;
            SWAPPINESS) [[ "$value" =~ ^[0-9]+$ && "$value" -ge 1 && "$value" -le 60 ]] || die "SWAPPINESS must be 1-60" ;;
            *) die "unknown key $key (tune knows only MLOCK THP NICE SWAPPINESS)" ;;
        esac
        want[$key]="$value"
    done
    # Preserve the prior values of everything we are about to touch, so a
    # failed tune can be rolled back to exactly the state before the call.
    port="$(conf_get PORT)"; port="${port:-8080}"
    declare -A prev
    prev[MLOCK]="$(conf_get MLOCK)"; if [[ -z "${prev[MLOCK]}" ]]; then prev[MLOCK]=0; fi
    prev[THP]="$(thp_current)"
    prev[NICE]="$(nice_current)"
    prev[SWAPPINESS]="$(swappiness_current)"
    declare -A new
    for key in MLOCK THP NICE SWAPPINESS; do
        new[$key]="${want[$key]:-${prev[$key]}}"
    done
    conf_backup=""; conf_touched=0
    if [[ -f "$CONF" ]]; then conf_backup="$CONF.tune-previous"; cp -p "$CONF" "$conf_backup"; fi
    dropin_backup=""; dropin_touched=0
    if [[ -f "$DROPIN" ]]; then dropin_backup="$DROPIN.previous"; cp -p "$DROPIN" "$dropin_backup"; fi
    rollback_tune() {
        if [[ "$conf_touched" == 1 && -n "$conf_backup" && -f "$conf_backup" ]]; then
            cp -p "$conf_backup" "$CONF"
        fi
        if [[ "$dropin_touched" == 1 ]]; then
            if [[ -n "$dropin_backup" && -f "$dropin_backup" ]]; then
                cp -p "$dropin_backup" "$DROPIN"
            else
                rm -f "$DROPIN"
            fi
            systemctl daemon-reload 2>/dev/null || true
        fi
        if [[ -n "${prev[THP]}" ]]; then echo "${prev[THP]}" > "$THP_PATH" 2>/dev/null || true; fi
        if [[ -n "${prev[SWAPPINESS]}" ]]; then echo "${prev[SWAPPINESS]}" > "$SWAPPINESS_PATH" 2>/dev/null || true; fi
        systemctl restart llama-server 2>/dev/null || true
        rm -f "$conf_backup" "$dropin_backup" 2>/dev/null || true
    }
    fail_tune() {
        rollback_tune
        log "tune rolled back: $*"
        echo "rolled back: $*" >&2
        exit 4
    }
    # MLOCK lives in the conf; nexus-llama-start turns MLOCK=1 into --mlock.
    if [[ -n "${want[MLOCK]:-}" && "${want[MLOCK]}" != "${prev[MLOCK]}" ]]; then
        conf_touched=1
        conf_set MLOCK "${want[MLOCK]}"
    fi
    # NICE and the memlock limit for --mlock go into the systemd drop-in.
    if [[ ( -n "${want[NICE]:-}" && "${want[NICE]}" != "${prev[NICE]}" ) ||
          ( -n "${want[MLOCK]:-}" && "${want[MLOCK]}" != "${prev[MLOCK]}" ) ]]; then
        dropin_touched=1
        apply_dropin "${new[NICE]}" "${new[MLOCK]}"
    fi
    if [[ -n "${want[THP]:-}" && "${want[THP]}" != "${prev[THP]}" ]]; then
        echo "${want[THP]}" > "$THP_PATH" 2>/dev/null || fail_tune "could not set THP=${want[THP]}"
    fi
    if [[ -n "${want[SWAPPINESS]:-}" && "${want[SWAPPINESS]}" != "${prev[SWAPPINESS]}" ]]; then
        echo "${want[SWAPPINESS]}" > "$SWAPPINESS_PATH" 2>/dev/null || fail_tune "could not set SWAPPINESS=${want[SWAPPINESS]}"
    fi
    restart_needed=0
    if [[ "$conf_touched" == 1 || "$dropin_touched" == 1 ]]; then restart_needed=1; fi
    if [[ "$restart_needed" == 1 ]]; then
        systemctl restart llama-server || fail_tune "systemctl restart llama-server failed"
    fi
    for _ in $(seq 1 "$HEALTH_WAIT"); do
        if curl -fs "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            tmp_state="$(mktemp)"
            for key in MLOCK THP NICE SWAPPINESS; do
                echo "$key=${new[$key]}" >> "$tmp_state"
            done
            install -d -m 0755 "$(dirname "$TUNE_STATE")"
            install -m 0644 "$tmp_state" "$TUNE_STATE"
            rm -f "$tmp_state" "$conf_backup" "$dropin_backup"
            log "tuned: $*"
            echo "tuned: $*"
            exit 0
        fi
        sleep 1
    done
    fail_tune "llama-server did not become healthy with: $*"
    ;;
*)
    die "usage: list | download <owner/repo> <file.gguf> | switch KEY=VALUE ... | tune KEY=VALUE ..."
    ;;
esac
