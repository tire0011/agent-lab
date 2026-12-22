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
#                                             SPEC_NGRAM_SIMPLE_MIN_HITS CTX THREADS PARALLEL PORT MLOCK
#                                             SLOT_SAVE)
#   nexus-llama-model tune MLOCK=0|1         (#974: OS tuning knob; the previous
#                                             config is kept in
#                                             $NEXUS_LLAMA_STATE_DIR/llama-tune.snapshot
#                                             and restored when llama-server does not
#                                             become healthy. #987: MLOCK=1 is only
#                                             offered/applied when the installed
#                                             llama-server accepts --mlock, otherwise
#                                             the tune is refused with a clear
#                                             message - an unsupported flag would
#                                             crash-loop the service)
#   nexus-llama-model tune NICE=-5..0        (#976: OS tuning knob; writes a systemd
#                                             drop-in with one Nice= line to
#                                             /etc/systemd/system/llama-server.service.d/20-nice.conf
#                                             (explicit Nice=0 for the default; unrelated
#                                             directives in a pre-existing drop-in are
#                                             preserved), then daemon-reload + restart;
#                                             the previous drop-in is part of the same
#                                             snapshot)
#   nexus-llama-model tune show              (report configured MLOCK, default 0)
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
# #987: the tune state lives OUTSIDE the deployed checkout (under /var/lib/nexus,
# like the agent database), so the checkout guard can never stash away the
# rollback snapshot - a failed health check must always be able to restore the
# previous env and drop-ins from here.
STATE_DIR="${NEXUS_LLAMA_STATE_DIR:-/var/lib/nexus/llama}"
SNAPSHOT="$STATE_DIR/llama-tune.snapshot"
PENDING="$STATE_DIR/llama-tune.pending"
FINALIZING="$STATE_DIR/llama-tune.finalizing"
RELOAD_PENDING="$STATE_DIR/llama-tune.reload"
# #987: cached result of one `llama-server --help` probe per binary version.
CAPS="$STATE_DIR/llama-server.capabilities"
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
# promote_dropin_snapshot and finalize_snapshot). That is intentional and
# safe: no drop-in existed before #976, so in practice the promoted half is
# .nice.absent; and if a drop-in was created by other means in the meantime,
# that state is the one paired with the conf current at that tune's start,
# so restore still applies a self-consistent pair. Once a companion exists it
# is never overwritten: the first known-good drop-in state wins, exactly like
# the first known-good conf - on the success path as well as on rollback.
#
# Finalization transaction (#984 review): $FINALIZING marks a snapshot
# finalization in progress. finalize_snapshot keeps $PENDING and the marker
# until BOTH halves (drop-in companion first, conf last) are in place, so an
# interruption or a failed companion move always leaves a state the next
# invocation completes (see lock_configuration) instead of a half-promoted
# snapshot that would be mistaken for a legacy one.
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

# Cache only successful help probes, keyed to the executable's identity and
# timestamps. Following symlinks also detects a replacement at either path.
mlock_supported() {
    local bin="${LLAMA_SERVER_BIN:-}" identity help supported=0 cache_tmp
    [[ -n "$bin" ]] || bin="$(command -v llama-server)" || return 1
    identity="$(stat -Lc '%d:%i:%s:%y:%z' -- "$bin")" || return 1
    if [[ -f "$CAPS" ]]; then
        case "$(<"$CAPS")" in
            "$identity mlock=1") return 0 ;;
            "$identity mlock=0") return 1 ;;
        esac
    fi
    help="$(timeout -k 2s 10s "$bin" --help 2>&1)" || return 1
    [[ "$(stat -Lc '%d:%i:%s:%y:%z' -- "$bin")" == "$identity" ]] || return 1
    if grep -qE '^[[:blank:]]*(-[^[:blank:],]+[,[:blank:]]+)*--mlock([[:blank:],=]|$)' <<< "$help"; then
        supported=1
    fi
    if mkdir -p -- "$STATE_DIR" && cache_tmp="$(mktemp -- "$CAPS.tmp.XXXXXXXX")"; then
        if ! printf '%s mlock=%s\n' "$identity" "$supported" > "$cache_tmp" ||
           ! mv -fT -- "$cache_tmp" "$CAPS"; then
            rm -f -- "$cache_tmp"
        fi
    fi
    [[ "$supported" == 1 ]]
}

require_mlock_support() {
    mlock_supported || die "MLOCK=1 refused: could not confirm that the installed llama-server accepts --mlock via llama-server --help; keep MLOCK=0"
}

# Stage each replacement beside its destination so the rename is atomic.
stage_copy() {
    staged="$(mktemp -- "$2.tmp.XXXXXXXX")" &&
        cp -p -- "$1" "$staged"
}

publish_staged() {
    mv -fT -- "$staged" "$1" || return 1
    staged=""
}

# Last value assigned to a key inside the [Service] section only (#984
# review): a Nice= line in any other section is preserved and ignored here,
# so e.g. " Nice = -5" in [Unit] cannot cause a false "already configured"
# result. Indented or whitespace-padded lines in [Service] ("  Nice=-5",
# "Nice = -5") still count, so a tune does not restart llama-server just
# because the line is not exactly "^Nice=". Surrounding whitespace of the
# value is trimmed.
dropin_get() { # key
    [[ -f "$DROPIN" ]] || return 0
    awk -v key="$1" '
        /^[[:space:]]*\[/ {
            header = $0
            sub(/^[[:space:]]*\[/, "", header)
            sub(/\].*$/, "", header)
            gsub(/[[:space:]]/, "", header)
            in_service = (header == "Service")
            next
        }
        in_service {
            line = $0
            sub(/^[[:space:]]+/, "", line)
            if (index(line, key) == 1) {
                rest = substr(line, length(key) + 1)
                sub(/^[[:space:]]*/, "", rest)
                if (substr(rest, 1, 1) == "=") {
                    value = substr(rest, 2)
                    gsub(/^[[:space:]]+/, "", value)
                    gsub(/[[:space:]]+$/, "", value)
                }
            }
        }
        END { if (value != "") print value }
    ' "$DROPIN" || true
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
        mv -fT -- "$PENDING.nice" "$SNAPSHOT.nice" || return 1
    else
        rm -f -- "$SNAPSHOT.nice" || return 1
    fi
    if [[ -f "$PENDING.nice.absent" ]]; then
        mv -fT -- "$PENDING.nice.absent" "$SNAPSHOT.nice.absent" || return 1
    else
        rm -f -- "$SNAPSHOT.nice.absent" || return 1
    fi
}

# Transactional snapshot finalization (#984 review): the first known-good
# conf wins (an existing $SNAPSHOT is kept, $PENDING is dropped) and the
# first known-good drop-in companion wins the same way (an existing companion
# is kept, the pending one is dropped); only a legacy snapshot without a
# companion gets the pending half promoted. The drop-in half is finalized
# FIRST and the conf half LAST, while $FINALIZING and $PENDING stay in place:
# losing $PENDING before the companion is published is the one unrecoverable
# ordering, so it is done last. Every step is idempotent, so an invocation
# interrupted anywhere in here can be completed by the next one.
finalize_snapshot() {
    : > "$FINALIZING" || return 1
    if [[ -f "$SNAPSHOT.nice" || -f "$SNAPSHOT.nice.absent" ]]; then
        rm -f -- "$PENDING.nice" "$PENDING.nice.absent" || return 1
    else
        promote_dropin_snapshot || return 1
    fi
    if [[ -f "$SNAPSHOT" ]]; then
        rm -f -- "$PENDING" || return 1
    else
        mv -fT -- "$PENDING" "$SNAPSHOT" || return 1
    fi
    rm -f -- "$FINALIZING" || return 1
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
        mkdir -p -- "$DROPIN_DIR" || return 1
        stage_copy "$1.nice" "$DROPIN" || return 1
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

# Write the drop-in with exactly one Nice= line in the [Service] section
# (explicit Nice=0 for the default), atomically. A pre-existing drop-in keeps
# its unrelated directives AND any Nice= lines outside [Service] - only
# Nice= assignments inside [Service] are removed (indented or
# whitespace-padded ones included) and the new Nice= line is added right
# after the [Service] header. Detection (dropin_get) and rewriting are
# section-aware in the same way (#984 review), so a Nice= line in another
# section can neither fake "already configured" nor be destroyed.
write_dropin() { # nice-value
    staged="$(mktemp -- "$DROPIN.tmp.XXXXXXXX")" || return 1
    if [[ -f "$DROPIN" ]]; then
        awk -v nice="Nice=$1" '
            /^[[:space:]]*\[/ {
                header = $0
                sub(/^[[:space:]]*\[/, "", header)
                sub(/\].*$/, "", header)
                gsub(/[[:space:]]/, "", header)
                in_service = (header == "Service")
                print
                if (in_service && !inserted) {
                    print nice
                    inserted = 1
                }
                next
            }
            in_service && /^[[:space:]]*Nice[[:space:]]*=/ { next }
            { print }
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
    if dropin_needs_apply "$PENDING"; then
        # Record the reload before replacing the file. On retry the file may
        # already match even though systemd still has the failed tune loaded.
        if ! : > "$RELOAD_PENDING" || ! apply_dropin_snapshot "$PENDING"; then
            echo "could not restore the llama-server drop-in from $PENDING" >&2
            return 1
        fi
    fi
    if [[ -f "$RELOAD_PENDING" ]]; then
        if ! systemctl daemon-reload || ! rm -f -- "$RELOAD_PENDING"; then
            echo "could not reload the restored llama-server drop-in; retry with $PENDING" >&2
            return 1
        fi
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
    # Keep the first known-good config even if the first tune failed, and the
    # first known-good drop-in state the same way. When the snapshot has no
    # drop-in companion yet (legacy pre-#976 snapshot), the pending companion
    # - the drop-in state observed at this tune's start - is promoted next to
    # the older conf; see the pairing rule above (#984). The transaction stays
    # recoverable ($FINALIZING + $PENDING) until both halves are finalized.
    if ! finalize_snapshot; then
        echo "could not finalize the tune snapshot; kept $FINALIZING and $PENDING for recovery on the next run" >&2
        return 1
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
    if [[ -f "$FINALIZING" ]]; then
        # A previous invocation was interrupted while finalizing the snapshot
        # transaction (or a companion move failed): complete it - every step
        # is idempotent - instead of treating the leftover state as an
        # in-flight tune and rolling it back (#984 review).
        if ! finalize_snapshot; then
            echo "could not complete the interrupted snapshot finalization; $FINALIZING kept for the next run" >&2
            exit 4
        fi
    fi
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
    config_keys=(MODEL_DIR MODEL DRAFT_MODEL DRAFT_MAX DRAFT_MIN "${SPEC_KEYS[@]}" CTX THREADS PARALLEL PORT MLOCK SLOT_SAVE)
    declare -A new
    for key in "${config_keys[@]}"; do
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
            SLOT_SAVE) [[ "$value" =~ ^[01]$ ]] || die "SLOT_SAVE must be 0 or 1" ;;
            *) die "unknown key $key" ;;
        esac
        new[$key]="$value"
    done
    # #987: never write MLOCK=1 into llama.env unless the installed
    # llama-server accepts --mlock.
    if [[ "${new[MLOCK]:-}" == "1" ]]; then
        require_mlock_support
    fi
    backup="$CONF.previous"
    [[ -f "$CONF" ]] && cp -p "$CONF" "$backup"
    staged="$(mktemp -- "$CONF.tmp.XXXXXXXX")"
    for key in "${config_keys[@]}"; do
        [[ -n "${new[$key]}" ]] && echo "$key=${new[$key]}"
    done > "$staged"
    chmod 0644 "$staged"
    publish_staged "$CONF"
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
        stage_copy "$backup" "$CONF"
        publish_staged "$CONF"
        systemctl restart llama-server
    fi
    log "switch rolled back, llama-server not healthy: $*"
    echo "rolled back: llama-server did not become healthy with: $*" >&2
    exit 4
    ;;
tune)
    shift
    [[ $# -eq 1 ]] || die "usage: tune show | tune MLOCK=0|1 | tune NICE=-5..0 | tune restore"
    if [[ "$1" == show ]]; then
        # Read the active config before entering the tune recovery path.
        # Report the setting before the start script's binary capability check.
        mlock=0
        if [[ -e "$CONF" || -L "$CONF" ]]; then
            [[ -f "$CONF" ]] || die "cannot read configuration at $CONF"
            mlock="$(awk '/^MLOCK=/ { enabled = ($0 == "MLOCK=1") } END { print enabled ? 1 : 0 }' < "$CONF")" ||
                die "cannot read configuration at $CONF"
        fi
        printf 'MLOCK=%s\n' "$mlock"
        exit 0
    fi
    # 0 is rejected, not test-only: it would make every tune fail and roll back.
    # Checked before anything is probed or written, so a refused tune leaves no
    # state behind.
    [[ "$TUNE_HEALTH_WAIT" =~ ^[1-9][0-9]{0,2}$ && "$TUNE_HEALTH_WAIT" -le 120 ]] ||
        die "tune health wait must be 1-120 seconds"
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
        *) die "unknown tune argument '$1' (only show, MLOCK=0|1, NICE=-5..0 or restore)" ;;
    esac
    lock_configuration
    [[ -f "$CONF" ]] || die "no configuration at $CONF"
    if [[ "$1" == MLOCK=1 ]]; then
        require_mlock_support
    fi
    if [[ "$tune_kind" == restore ]]; then
        [[ -f "$SNAPSHOT" ]] || die "no tune snapshot at $SNAPSHOT"
        if [[ "$(grep '^MLOCK=' "$SNAPSHOT" | tail -1 || true)" == MLOCK=1 ]]; then
            require_mlock_support
        fi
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
    # Publish the env last. Its presence makes both halves recoverable.
    save_current_dropin "$PENDING"
    stage_copy "$CONF" "$PENDING"
    publish_staged "$PENDING"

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
        # The tune is committed (llama-server healthy): from here on nothing
        # may roll the configuration back, only the snapshot transaction is
        # finalized. Retention rules (#984): the first known-good conf and the
        # first known-good drop-in companion win - an existing $SNAPSHOT (or
        # companion) is kept, only a legacy snapshot without a companion gets
        # the pending half promoted.
        tune_in_progress=0
        if ! finalize_snapshot; then
            log "ALERT: snapshot finalization failed after successful tune $1; $FINALIZING and $PENDING kept for recovery on the next run"
            echo "WARNING: tune $1 is applied and healthy, but the snapshot was not finalized; the next run completes it (kept: $FINALIZING)" >&2
            exit 0
        fi
        log "tuned: $1 (first known-good state kept at $SNAPSHOT)"
        echo "tuned: $1 (first known-good state kept at $SNAPSHOT)"
    fi
    ;;
*)
    die "usage: list | download <owner/repo> <file.gguf> | switch KEY=VALUE ... | tune show | tune MLOCK=0|1 | tune NICE=-5..0 | tune restore"
    ;;
esac
