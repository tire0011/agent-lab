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

# The sudo entry point always uses the installed paths and system binaries.
# Direct invocations can use fixtures for unprivileged repository tests.
if [[ -n "${SUDO_UID:-}" || "$0" == /usr/local/sbin/nexus-llama-model ]]; then
    export PATH=/usr/sbin:/usr/bin:/sbin:/bin
    unset TMPDIR NEXUS_LLAMA_CONF NEXUS_LLAMA_MODEL_DIR NEXUS_LLAMA_MAX_BYTES \
        NEXUS_LLAMA_SPARE_BYTES NEXUS_LLAMA_HEALTH_WAIT NEXUS_LLAMA_TUNE_STATE \
        NEXUS_LLAMA_DROPIN_DIR NEXUS_LLAMA_THP_PATH NEXUS_LLAMA_SWAPPINESS_PATH
fi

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

# Serialize configuration changes, including their health checks and rollback.
lock_config() {
    exec 9>"$CONF.lock"
    flock -x 9
}

thp_current() {
    sed -nE 's/.*\[(never|madvise|always)\].*/\1/p' "$THP_PATH"
}

wait_healthy() {
    local port="$1" attempt
    for ((attempt=0; attempt<HEALTH_WAIT; attempt++)); do
        if curl -q -fs --max-time 1 --noproxy '*' "http://127.0.0.1:$port/health" >/dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

restore_file() {
    local backup="$1" target="$2"
    if [[ -f "$backup" ]]; then
        cp -p "$backup" "$target"
    else
        rm -f "$target"
    fi
}

rollback_tune() {
    local status="$1" failed=0
    trap - EXIT
    trap '' HUP INT TERM
    if (( status != 0 )); then
        if (( conf_touched )); then
            restore_file "$snapshot/conf" "$CONF" || failed=1
        fi
        if (( dropin_touched )); then
            restore_file "$snapshot/dropin" "$DROPIN" || failed=1
            if (( ! dropin_dir_existed )); then rmdir "$DROPIN_DIR" 2>/dev/null || true; fi
            systemctl daemon-reload || failed=1
        fi
        if (( thp_touched )); then
            printf '%s\n' "$old_thp" > "$THP_PATH" || failed=1
        fi
        if (( swap_touched )); then
            printf '%s\n' "$old_swap" > "$SWAPPINESS_PATH" || failed=1
        fi
        if (( restart_attempted )); then
            { systemctl restart llama-server && wait_healthy "$port"; } || failed=1
        fi
        if (( failed )); then
            echo "rollback incomplete: $failure (snapshot retained at $snapshot)" >&2
            log "tune rollback incomplete: $failure"
            exit 5
        fi
        echo "rolled back: $failure" >&2
        log "tune rolled back: $failure"
        status=4
    fi
    if [[ -n "$state_tmp" ]]; then rm -f "$state_tmp"; fi
    rm -rf "$snapshot"
    exit "$status"
}

case "${1:-}" in
list)
    echo "models in $MODEL_DIR:"
    ls -1 "$MODEL_DIR" 2>/dev/null | grep -E '\.gguf$' | sed 's/^/  /' || true
    echo "current configuration:"
    sed 's/^/  /' "$CONF" 2>/dev/null || echo "  (none)"
    if [[ -f "$TUNE_STATE" ]]; then
        echo "OS tuning (#699):"
        echo "  (last successful requests)"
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
    lock_config
    declare -A new
    for key in MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT MLOCK; do
        new[$key]="$(conf_get "$key")"
    done
    new[MODEL_DIR]="${new[MODEL_DIR]:-$MODEL_DIR}"
    for pair in "$@"; do
        [[ "$pair" == *=* ]] || die "expected KEY=VALUE"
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
    snapshot="$(mktemp -d)"
    trap 'rm -rf "$snapshot"' EXIT
    if [[ -f "$CONF" ]]; then cp -p "$CONF" "$snapshot/conf"; fi
    for key in MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT MLOCK; do
        if [[ -n "${new[$key]}" ]]; then echo "$key=${new[$key]}"; fi
    done > "$snapshot/new-conf"
    install -m 0644 "$snapshot/new-conf" "$CONF"
    port="${new[PORT]:-8080}"
    if systemctl restart llama-server && wait_healthy "$port"; then
        log "switched: $*"
        echo "switched: $*"
        exit 0
    fi
    restore_file "$snapshot/conf" "$CONF"
    if ! systemctl restart llama-server; then
        echo "previous configuration restored, but llama-server restart failed" >&2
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
        [[ "$pair" == *=* ]] || die "expected KEY=VALUE"
        key="${pair%%=*}"; value="${pair#*=}"
        case "$key" in
            MLOCK) [[ "$value" =~ ^[01]$ ]] || die "MLOCK must be 0 or 1" ;;
            THP) [[ "$value" =~ ^(never|madvise|always)$ ]] || die "THP must be never, madvise or always" ;;
            NICE) [[ "$value" =~ ^(0|-[1-5])$ ]] || die "NICE must be -5..0" ;;
            SWAPPINESS) [[ "$value" =~ ^([1-9]|[1-5][0-9]|60)$ ]] || die "SWAPPINESS must be 1-60" ;;
            *) die "unknown key $key (tune knows only MLOCK THP NICE SWAPPINESS)" ;;
        esac
        want[$key]="$value"
    done
    lock_config
    port="$(conf_get PORT)"; port="${port:-8080}"
    [[ "$port" =~ ^[0-9]{1,5}$ ]] || die "invalid health port in config"
    old_thp=""; old_swap=""
    if [[ -v 'want[THP]' ]]; then
        old_thp="$(thp_current)"
        [[ -n "$old_thp" ]] || die "cannot read current THP mode"
    fi
    if [[ -v 'want[SWAPPINESS]' ]]; then
        read -r old_swap < "$SWAPPINESS_PATH" || die "cannot read current swappiness"
        [[ "$old_swap" =~ ^[0-9]{1,3}$ ]] || die "cannot read current swappiness"
    fi

    snapshot="$(mktemp -d)"
    state_tmp=""
    conf_touched=0; dropin_touched=0; thp_touched=0; swap_touched=0; restart_attempted=0
    failure="could not snapshot configuration"
    trap 'rollback_tune "$?"' EXIT
    trap 'failure="tune interrupted"; exit 1' HUP INT TERM
    if [[ -f "$CONF" ]]; then cp -p "$CONF" "$snapshot/conf"; fi
    dropin_dir_existed=0
    if [[ -d "$DROPIN_DIR" ]]; then dropin_dir_existed=1; fi
    if [[ -f "$DROPIN" ]]; then cp -p "$DROPIN" "$snapshot/dropin"; fi

    if [[ -v 'want[MLOCK]' ]]; then
        failure="could not update MLOCK configuration"
        if [[ -f "$snapshot/conf" ]]; then
            grep -v '^MLOCK=' "$snapshot/conf" > "$snapshot/new-conf" || [[ $? == 1 ]]
        fi
        printf 'MLOCK=%s\n' "${want[MLOCK]}" >> "$snapshot/new-conf"
        conf_touched=1
        install -m 0644 "$snapshot/new-conf" "$CONF"
    fi
    if [[ -v 'want[MLOCK]' || -v 'want[NICE]' ]]; then
        failure="could not update systemd drop-in"
        # Preserve only the other setting from this helper's own drop-in.
        nice="$(sed -nE 's/^Nice=(0|-[1-5])$/\1/p' "$snapshot/dropin" 2>/dev/null | tail -1 || true)"
        memlock="$(sed -n 's/^LimitMEMLOCK=\(infinity\)$/\1/p' "$snapshot/dropin" 2>/dev/null | tail -1 || true)"
        nice="${want[NICE]:-$nice}"
        case "${want[MLOCK]:-}" in
            0) memlock="" ;;
            1) memlock=infinity ;;
        esac
        dropin_touched=1
        if [[ -n "$nice" || -n "$memlock" ]]; then
            {
                echo '[Service]'
                if [[ -n "$nice" ]]; then echo "Nice=$nice"; fi
                if [[ -n "$memlock" ]]; then echo "LimitMEMLOCK=$memlock"; fi
            } > "$snapshot/new-dropin"
            install -d -m 0755 "$DROPIN_DIR"
            install -m 0644 "$snapshot/new-dropin" "$DROPIN"
        else
            rm -f "$DROPIN"
        fi
        failure="could not reload systemd"
        systemctl daemon-reload
    fi
    if [[ -v 'want[THP]' && "${want[THP]}" != "$old_thp" ]]; then
        failure="could not set THP"
        thp_touched=1
        printf '%s\n' "${want[THP]}" > "$THP_PATH"
    fi
    if [[ -v 'want[SWAPPINESS]' && "${want[SWAPPINESS]}" != "$old_swap" ]]; then
        failure="could not set swappiness"
        swap_touched=1
        printf '%s\n' "${want[SWAPPINESS]}" > "$SWAPPINESS_PATH"
    fi
    if (( conf_touched || dropin_touched )); then
        failure="systemctl restart llama-server failed"
        restart_attempted=1
        systemctl restart llama-server
    fi
    failure="llama-server did not become healthy with: $*"
    wait_healthy "$port"

    failure="could not record tune settings"
    state_tmp="$(mktemp "$TUNE_STATE.XXXXXX")"
    for key in MLOCK THP NICE SWAPPINESS; do
        value="${want[$key]:-}"
        if [[ -z "$value" && -f "$TUNE_STATE" ]]; then
            value="$(sed -n "s/^$key=//p" "$TUNE_STATE" | tail -1)"
        fi
        if [[ -n "$value" ]]; then printf '%s=%s\n' "$key" "$value"; fi
    done > "$state_tmp"
    chmod 0644 "$state_tmp"
    # Commit the transaction before handling any further signals.
    trap '' HUP INT TERM
    mv -fT "$state_tmp" "$TUNE_STATE"
    trap - EXIT
    rm -rf "$snapshot"
    log "tuned: $*"
    echo "tuned: $*"
    ;;
*)
    die "usage: list | download <owner/repo> <file.gguf> | switch KEY=VALUE ... | tune KEY=VALUE ..."
    ;;
esac
