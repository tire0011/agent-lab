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
#                                             SPEC_NGRAM_SIMPLE_MIN_HITS CTX THREADS PARALLEL PORT MLOCK)
#   nexus-llama-model tune MLOCK=0|1         (#974: OS tuning knob; the previous
#                                             config is kept in
#                                             $NEXUS_LLAMA_STATE_DIR/llama-tune.snapshot
#                                             and restored when llama-server does not
#                                             become healthy)
#   nexus-llama-model tune NICE=-5..0        (#976: OS tuning knob; writes a systemd
#                                             drop-in with one Nice= line to
#                                             /etc/systemd/system/llama-server.service.d/20-nice.conf
#                                             (explicit Nice=0 for the default; unrelated
#                                             directives in a pre-existing drop-in are
#                                             preserved), then daemon-reload + restart;
#                                             the previous drop-in is part of the same
#                                             snapshot)
#   nexus-llama-model tune restore           (write the snapshot back)
#
# Downloads come only from huggingface.co, only .gguf, within a size limit and
# with disk space to spare. A switch that leaves llama-server unhealthy is
# rolled back to the previous configuration.

set -euo pipefail

CONF="${NEXUS_LLAMA_CONF:-/etc/agent-lab/llama.env}"
MODEL_DIR="${NEXUS_LLAMA_MODEL_DIR:-/opt/local-models}"
MAX_BYTES="${NEXUS_LLAMA_MAX_BYTES:-6442450944}"   # 6 GiB
SPARE_BYTES="${NEXUS_LLAMA_SPARE_BYTES:-2147483648}" # keep 2 GiB free
HEALTH_WAIT="${NEXUS_LLAMA_HEALTH_WAIT:-180}"
TUNE_HEALTH_WAIT="${NEXUS_LLAMA_TUNE_HEALTH_WAIT:-120}"   # 1-120 s; 0 is rejected
STATE_DIR="${NEXUS_LLAMA_STATE_DIR:-/agent/state}"
SNAPSHOT="$STATE_DIR/llama-tune.snapshot"
PENDING="$STATE_DIR/llama-tune.pending"
# #976: the tune snapshot covers the llama-server systemd drop-in as well:
# $SNAPSHOT.nice holds a copy of the drop-in, $SNAPSHOT.nice.absent marks that
# no drop-in existed (same pair again with the $PENDING prefix while a tune
# is in flight).
#
# Pairing rule (#984): $SNAPSHOT.nice/.nice.absent is the drop-in half of the
# $SNAPSHOT conf - "tune restore" applies both halves as one state. A
# llama-tune.snapshot written before #976 (an MLOCK-only tune) has no
# companion. In that legacy case the first tune afterwards promotes the
# drop-in state observed at its start next to the older conf (see
# promote_dropin_snapshot and rollback_tune). That is intentional and safe:
# no drop-in existed before #976, so in practice the promoted half is
# .nice.absent; and if a drop-in was created by other means in the meantime,
# that state is the one paired with the conf current at that tune's start,
# so restore still applies a self-consistent pair. Once a companion exists it
# is never overwritten: the first known-good drop-in state wins, exactly like
# the first known-good conf.
DROPIN_DIR="${NEXUS_LLAMA_DROPIN_DIR:-/etc/systemd/system/llama-server.service.d}"
DROPIN="$DROPIN_DIR/20-nice.conf"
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

# Stage each replacement beside its destination so the rename is atomic.
stage_copy() {
    staged="$(mktemp -- "$2.tmp.XXXXXXXX")" &&
        cp -p -- "$1" "$staged"
}

publish_staged() {
    mv -fT -- "$staged" "$1" || return 1
    staged=""
}

# Last assigned value of a key, tolerating indented or whitespace-padded
# lines (#984): "  Nice=-5" or "Nice = -5" still count as configured, so a
# tune does not restart llama-server just because the line is not exactly
# "^Nice=". Surrounding whitespace of the value is trimmed.
dropin_get() {
    grep -E "^[[:space:]]*$1[[:space:]]*=" "$DROPIN" 2>/dev/null | tail -1 \
        | cut -d= -f2- | sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' || true
}

# Capture the current drop-in state (content or absence) under a snapshot
# prefix ($PENDING or $SNAPSHOT): <prefix>.nice copies the file,
# <prefix>.nice.absent marks that no drop-in existed.
save_current_dropin() { # prefix
    if [[ -f "$DROPIN" ]]; then
        stage_copy "$DROPIN" "$1.nice"
        publish_staged "$1.nice"
        rm -f -- "$1.nice.absent"
    else
        rm -f -- "$1.nice"
        : > "$1.nice.absent"
    fi
}

# Move the in-flight drop-in state over the snapshot pair. Callers only call
# this when $SNAPSHOT has no companion yet (legacy pre-#976 snapshot, or a
# first tune), so the promoted half is the drop-in state observed at the
# start of the tune that is also promoting its conf - the two halves come
# from the same moment (#984).
promote_dropin_snapshot() {
    if [[ -f "$PENDING.nice" ]]; then
        mv -fT -- "$PENDING.nice" "$SNAPSHOT.nice"
    else
        rm -f -- "$SNAPSHOT.nice"
    fi
    if [[ -f "$PENDING.nice.absent" ]]; then
        mv -fT -- "$PENDING.nice.absent" "$SNAPSHOT.nice.absent"
    else
        rm -f -- "$SNAPSHOT.nice.absent"
    fi
}

dropin_needs_apply() { # prefix: true when $DROPIN differs from the snapshotted state
    if [[ -f "$1.nice.absent" ]]; then
        [[ -e "$DROPIN" ]]
    elif [[ -f "$1.nice" ]]; then
        [[ ! -f "$DROPIN" ]] || ! cmp -s -- "$DROPIN" "$1.nice"
    else
        return 1
    fi
}

apply_dropin_snapshot() { # prefix: write $DROPIN back from <prefix>.nice(.absent)
    if [[ -f "$1.nice.absent" ]]; then
        rm -f -- "$DROPIN"
    elif [[ -f "$1.nice" ]]; then
        stage_copy "$1.nice" "$DROPIN"
        publish_staged "$DROPIN"
    fi
}

dropin_matches_snapshot() {
    if [[ -f "$SNAPSHOT.nice.absent" ]]; then
        [[ ! -e "$DROPIN" ]]
    elif [[ -f "$SNAPSHOT.nice" ]]; then
        [[ -f "$DROPIN" ]] && cmp -s -- "$DROPIN" "$SNAPSHOT.nice"
    else
        # No companion: a legacy pre-#976 snapshot. Nothing to compare
        # against, so the drop-in is considered matching (#984).
        return 0
    fi
}

# Restore the drop-in from a snapshot prefix when it differs, then make
# systemd pick the change up.
reload_if_dropin_changed() { # prefix
    if dropin_needs_apply "$1"; then
        apply_dropin_snapshot "$1" || return 1
        systemctl daemon-reload || return 1
    fi
}

# Write the drop-in with exactly one Nice= line (explicit Nice=0 for the
# default), atomically. A pre-existing drop-in keeps its unrelated
# directives: old Nice= lines are dropped, everything else is preserved and
# the new Nice= line is added to the [Service] section. Removal matches the
# same relaxed pattern as dropin_get (#984): indented or whitespace-padded
# Nice= lines in any section count as old Nice= lines and are removed, so
# detection and removal can never disagree about what "a Nice= line" is.
write_dropin() { # nice-value
    staged="$(mktemp -- "$DROPIN.tmp.XXXXXXXX")" || return 1
    if [[ -f "$DROPIN" ]]; then
        awk -v nice="Nice=$1" '
            /^[[:space:]]*Nice[[:space:]]*=/ { next }
            {
                print
                if (!inserted && $0 ~ /^[[:space:]]*\[Service\]/) {
                    print nice
                    inserted = 1
                }
            }
            END {
                if (!inserted) {
                    print "[Service]"
                    print nice
                }
            }
        ' "$DROPIN" > "$staged" || return 1
    else
        printf '[Service]\nNice=%s\n' "$1" > "$staged" || return 1
    fi
    chmod 0644 "$staged" || return 1
    publish_staged "$DROPIN"
}

rollback_tune() {
    echo "rolling back llama-server configuration" >&2
    if ! stage_copy "$PENDING" "$CONF" || ! publish_staged "$CONF"; then
        echo "could not restore $CONF from $PENDING" >&2
        return 1
    fi
    if ! reload_if_dropin_changed "$PENDING"; then
        echo "could not restore the llama-server drop-in from $PENDING" >&2
        return 1
    fi
    if ! systemctl restart llama-server; then
        # llama.env is already restored, but llama-server may stay down until
        # someone acts. Say so loudly on stderr and in the syslog, and keep
        # $PENDING so the next invocation retries the rollback.
        log "ALERT: rollback restart failed; $CONF restored from $PENDING but llama-server may be down; run 'systemctl restart llama-server' or re-run this command"
        echo "ERROR: rollback restart failed - $CONF was restored, but llama-server may still be DOWN" >&2
        echo "ACTION NEEDED: run 'systemctl restart llama-server' now, or re-run this command to retry the rollback (recovery copy kept at $PENDING)" >&2
        return 1
    fi
    # Keep the first known-good config even if the first tune failed.
    if [[ -f "$SNAPSHOT" ]]; then
        rm -f -- "$PENDING"
    else
        mv -fT -- "$PENDING" "$SNAPSHOT"
    fi
    # ... and the first known-good drop-in state the same way. When the
    # snapshot has no drop-in companion yet (legacy pre-#976 snapshot), the
    # pending companion - the drop-in state observed at this tune's start -
    # is promoted next to the older conf; see the pairing rule above (#984).
    if [[ -f "$SNAPSHOT.nice" || -f "$SNAPSHOT.nice.absent" ]]; then
        rm -f -- "$PENDING.nice" "$PENDING.nice.absent"
    else
        promote_dropin_snapshot
    fi
}

cleanup_tune() {
    local status=$?
    trap '' HUP INT TERM
    if [[ -n "$staged" ]]; then
        rm -f -- "$staged" || status=4
        staged=""
    fi
    if [[ "$tune_in_progress" == 1 && -f "$PENDING" ]]; then
        rollback_tune || status=4
        if [[ -n "$staged" ]]; then
            rm -f -- "$staged" || status=4
        fi
    fi
    exit "$status"
}

lock_configuration() {
    # Serialize switch and tune using the directory inode, which stays in place
    # when llama.env is replaced. A later invocation can recover a killed tune.
    exec {conf_lock}<"$(dirname -- "$CONF")"
    flock -x "$conf_lock"
    staged=""
    tune_in_progress=0
    trap cleanup_tune EXIT
    trap 'exit 129' HUP
    trap 'exit 130' INT
    trap 'exit 143' TERM
    if [[ -f "$PENDING" ]]; then
        rollback_tune || exit 4
    fi
}

wait_for_tuned_server() {
    local port
    port="$(conf_get PORT)"
    timeout "${TUNE_HEALTH_WAIT}s" bash -c '
        until curl -fs --max-time 1 "$1" >/dev/null 2>&1; do
            sleep 1
        done
    ' bash "http://127.0.0.1:${port:-8080}/health"
}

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
    lock_configuration
    declare -A new
    for key in MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT MLOCK; do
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
            MLOCK) [[ "$value" =~ ^[01]$ ]] || die "MLOCK must be 0 or 1" ;;
            *) die "unknown key $key" ;;
        esac
        new[$key]="$value"
    done
    backup="$CONF.previous"
    [[ -f "$CONF" ]] && cp -p "$CONF" "$backup"
    tmpconf="$(mktemp)"
    for key in MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT MLOCK; do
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
    shift
    [[ $# -eq 1 ]] || die "usage: tune MLOCK=0|1 | tune NICE=-5..0 | tune restore"
    case "$1" in
        restore) tune_kind=restore ;;
        MLOCK=*)
            [[ "$1" =~ ^MLOCK=[01]$ ]] || die "MLOCK must be 0 or 1"
            tune_kind=mlock ;;
        NICE=*)
            case "$1" in
                NICE=-5|NICE=-4|NICE=-3|NICE=-2|NICE=-1|NICE=0) tune_kind=nice ;;
                *) die "NICE must be -5..0" ;;
            esac ;;
        *) die "unknown tune argument '$1' (only MLOCK=0|1, NICE=-5..0 or restore)" ;;
    esac
    # 0 is rejected, not test-only: it would make every tune fail and roll back.
    [[ "$TUNE_HEALTH_WAIT" =~ ^[1-9][0-9]{0,2}$ && "$TUNE_HEALTH_WAIT" -le 120 ]] ||
        die "tune health wait must be 1-120 seconds"
    lock_configuration
    [[ -f "$CONF" ]] || die "no configuration at $CONF"
    if [[ "$tune_kind" == restore ]]; then
        [[ -f "$SNAPSHOT" ]] || die "no tune snapshot at $SNAPSHOT"
        if cmp -s -- "$CONF" "$SNAPSHOT" && dropin_matches_snapshot; then
            echo "already restored: $SNAPSHOT"
            exit 0
        fi
    elif [[ "$tune_kind" == mlock && "$(conf_get MLOCK)" == "${1#*=}" ]]; then
        echo "already configured: $1"
        exit 0
    elif [[ "$tune_kind" == nice && "$(dropin_get Nice)" == "${1#*=}" ]]; then
        echo "already configured: $1"
        exit 0
    fi

    # Only the state dir is needed here; the drop-in dir is created on demand
    # by a NICE tune, so MLOCK tunes and restores also work where it does not
    # exist yet.
    mkdir -p -- "$STATE_DIR"
    tune_in_progress=1
    stage_copy "$CONF" "$PENDING"
    publish_staged "$PENDING"
    save_current_dropin "$PENDING"

    # From here on the pending snapshot exists, so every failure below exits
    # through cleanup_tune, which rolls back BOTH the llama configuration and
    # the systemd drop-in from the pending state (and restarts llama-server).
    if [[ "$tune_kind" == restore ]]; then
        # Transactional restore: apply the snapshotted drop-in first, then
        # publish the snapshotted conf; a failure in either rolls both back.
        if ! reload_if_dropin_changed "$SNAPSHOT"; then
            echo "could not restore the llama-server drop-in during tune restore" >&2
            exit 4
        fi
        stage_copy "$SNAPSHOT" "$CONF"
        publish_staged "$CONF"
    elif [[ "$tune_kind" == nice ]]; then
        # The conf does not change for a NICE tune; only the drop-in is
        # written, and any failure rolls the drop-in back from the pending
        # state.
        if ! mkdir -p -- "$DROPIN_DIR"; then
            echo "could not create $DROPIN_DIR" >&2
            exit 4
        fi
        if ! write_dropin "${1#*=}"; then
            echo "could not write $DROPIN" >&2
            exit 4
        fi
        if ! systemctl daemon-reload; then
            echo "systemctl daemon-reload failed during tune $1" >&2
            exit 4
        fi
    else
        stage_copy "$PENDING" "$CONF"
        awk -v setting="$1" '!/^MLOCK=/; END { print setting }' "$PENDING" > "$staged"
        publish_staged "$CONF"
    fi
    if ! systemctl restart llama-server; then
        echo "llama-server restart failed during tune $1" >&2
        exit 4
    fi
    if ! wait_for_tuned_server; then
        echo "llama-server did not become healthy after tune $1" >&2
        exit 4
    fi
    if [[ "$tune_kind" == restore ]]; then
        rm -f -- "$PENDING" "$PENDING.nice" "$PENDING.nice.absent"
        log "tune restore: wrote $SNAPSHOT back to $CONF"
        echo "restored: $SNAPSHOT"
    else
        # Conf and drop-in state move into the snapshot together; both were
        # captured at the same moment (the start of this tune), so the
        # snapshot pair stays consistent (#984).
        mv -fT -- "$PENDING" "$SNAPSHOT"
        promote_dropin_snapshot
        log "tuned: $1 (previous config kept at $SNAPSHOT)"
        echo "tuned: $1 (previous config kept at $SNAPSHOT)"
    fi
    ;;
*)
    die "usage: list | download <owner/repo> <file.gguf> | switch KEY=VALUE ... | tune MLOCK=0|1 | tune NICE=-5..0 | tune restore"
    ;;
esac
