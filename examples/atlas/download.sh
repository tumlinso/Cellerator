#!/usr/bin/env bash
set -euo pipefail

root=${ATLAS_DATA_ROOT:-/mnt/block/embryo}
scope=${ATLAS_SCOPE:-somite}
studies=${ATLAS_STUDIES:-cambridge,guangzhou}
manifest=${ATLAS_MANIFEST:-$(dirname -- "${BASH_SOURCE[0]}")/sources.tsv}
progress_seconds=${ATLAS_PROGRESS_SECONDS:-10}
attempts=${ATLAS_ATTEMPTS:-4}

die() {
    printf 'atlas download: %s\n' "$*" >&2
    exit 1
}

case ${1:-} in
    --help)
        cat <<'HELP'
Usage: download.sh [--list]

ATLAS_DATA_ROOT         Destination directory, default /mnt/block/embryo
ATLAS_SCOPE             somite or full, default somite
ATLAS_STUDIES           Comma-separated studies: cambridge, guangzhou, mela
                        Default: cambridge,guangzhou
ATLAS_PROGRESS_SECONDS  Seconds between byte updates, default 10
ATLAS_ATTEMPTS          Consecutive attempts without progress, default 4
ATLAS_MANIFEST          Override the bundled source manifest
HELP
        exit 0 ;;
    ''|--list) ;;
    *) die 'expected --list or --help' ;;
esac
(( $# <= 1 )) || die 'expected at most one argument'
[[ $scope == somite || $scope == full ]] || die 'ATLAS_SCOPE must be somite or full'
[[ $studies =~ ^(cambridge|guangzhou|mela)(,(cambridge|guangzhou|mela))*$ ]] ||
    die 'ATLAS_STUDIES must list cambridge, guangzhou, or mela, comma-separated'
[[ $progress_seconds =~ ^[1-9][0-9]?$ && $attempts =~ ^[1-9][0-9]?$ ]] ||
    die 'ATLAS_PROGRESS_SECONDS and ATLAS_ATTEMPTS must be integers from 1 to 99'
[[ -r $manifest ]] || die "cannot read $manifest"

declare -a paths=() urls=() sizes=() checksums=()
declare -A seen=()
{
    IFS= read -r header
    [[ $header == $'scope\tstudy\tpath\turl\tbytes\tchecksum' ]] ||
        die "invalid header in $manifest"
    while IFS=$'\t' read -r group study path url bytes checksum extra || [[ -n ${group:-} ]]; do
        [[ $group == somite || $group == full ]] || die "invalid scope in $manifest"
        [[ $study == cambridge || $study == guangzhou || $study == mela ]] || die "invalid study in $manifest"
        [[ $path =~ ^[a-zA-Z0-9._/-]+$ && $path == "$study/"* && $path != */ &&
           /$path/ != */../* && /$path/ != */./* && $path != *//* ]] ||
            die "invalid relative path $path"
        [[ $url =~ ^https?://[^[:space:]]+$ && -z $extra ]] || die "invalid URL row for $path"
        [[ $bytes == - || $bytes =~ ^[1-9][0-9]{0,15}$ ]] || die "invalid byte count for $path"
        [[ $checksum == - || $checksum =~ ^md5:[a-f0-9]{32}$ ||
           $checksum =~ ^sha256:[a-f0-9]{64}$ || $checksum =~ ^git-blob-sha1:[a-f0-9]{40}$ ]] ||
            die "invalid checksum for $path"
        [[ -z ${seen[$path]+found} ]] || die "duplicate path $path"
        seen[$path]=1
        [[ $group == somite || $scope == full ]] || continue
        [[ ,$studies, == *,"$study",* ]] || continue
        paths+=("$path")
        urls+=("$url")
        sizes+=("$bytes")
        checksums+=("$checksum")
    done
} < "$manifest"
total=${#paths[@]}
(( total > 0 )) || die 'the selected scope and studies contain no files'
if [[ ${1:-} == --list ]]; then
    printf '%s\n' "${paths[@]}"
    exit 0
fi

for command in curl flock stat awk od tr ln; do
    command -v "$command" >/dev/null || die "required command missing: $command"
done

curl_options=(--disable --globoff --location --fail --silent --show-error --connect-timeout 20
              --max-redirs 8 --proto '=https,http' --proto-redir '=https,http')

log() {
    printf '[%s/%s] %s %s\n' "$index" "$total" "$relative" "$*" >&2
}

file_size() {
    if [[ -f $1 ]]; then
        stat -c '%s' -- "$1"
    else
        printf '0\n'
    fi
}

remote_size() {
    local bytes
    bytes=$(curl "${curl_options[@]}" --head --max-time 45 -- "$url" |
        awk '/^HTTP\// { bytes = "" }
             tolower($1) == "content-length:" { bytes = $2; sub(/\r$/, "", bytes) }
             END { print bytes }') || return 1
    [[ $bytes =~ ^[1-9][0-9]{0,15}$ ]] || return 1
    printf '%s\n' "$bytes"
}

valid_file() {
    local file=$1 size signature actual
    [[ -f $file && ! -L $file ]] || return 1
    size=$(file_size "$file") || return 1
    (( size > 0 )) && [[ $size == "$expected" || $expected == - ]] || return 1
    case $relative in
        *.gz)
            signature=$(od -An -tx1 -N2 -- "$file" | tr -d '[:space:]') || return 1
            [[ $signature == 1f8b ]] || return 1 ;;
        *.h5ad)
            signature=$(od -An -tx1 -N8 -- "$file" | tr -d '[:space:]') || return 1
            [[ $signature == 894844460d0a1a0a ]] || return 1 ;;
    esac
    if [[ $checksum != - ]]; then
        log "verifying ${checksum%%:*} of $size bytes"
        case $checksum in
            md5:*) actual=$(md5sum < "$file") || return 1 ;;
            sha256:*) actual=$(sha256sum < "$file") || return 1 ;;
            git-blob-sha1:*) actual=$({ printf 'blob %s\0' "$size" && cat -- "$file"; } | sha1sum) || return 1 ;;
        esac
        [[ ${actual%% *} == "${checksum#*:}" ]] || return 1
    fi
}

receipt_identity() {
    printf '%s\n%s\n%s\n' "$url" "$declared" "$checksum"
    stat -c '%d:%i:%s:%y:%z' -- "$output"
}

save_receipt() {
    local stamp
    stamp=$(mktemp -- "$output.verified.XXXXXXXX") || return 1
    if ! receipt_identity > "$stamp" || ! mv -fT -- "$stamp" "$receipt"; then
        rm -f -- "$stamp"
        return 1
    fi
}

progress() {
    local size
    size=$(file_size "$partial") || return
    if [[ -n $chunk ]]; then size=$((size + $(file_size "$chunk"))); fi
    if [[ $expected != - ]]; then
        log "$size/$expected bytes ($((size * 100 / expected))%)"
    else
        log "$size bytes"
    fi
}

watch_transfer() {
    local timer=''
    trap 'if [[ -n $timer ]]; then kill "$timer" 2>/dev/null || :; wait "$timer" 2>/dev/null || :; fi; exit 0' TERM
    while :; do
        sleep "$progress_seconds" &
        timer=$!
        wait "$timer"
        progress
    done
}

download() {
    local relative=$1 url=$2 declared=$3 checksum=$4
    local output=$root/$relative partial=$root/$relative.part receipt=$root/$relative.verified
    local expected=$declared current identity result attempt=1 transfer_ok=0
    local end bytes range
    local -a request
    chunk=''
    headers=''
    transfer=''
    watcher=''
    trap 'if [[ -n $transfer ]]; then kill "$transfer" 2>/dev/null || :; wait "$transfer" 2>/dev/null || :; fi
          if [[ -n $watcher ]]; then kill "$watcher" 2>/dev/null || :; wait "$watcher" 2>/dev/null || :; fi
          if [[ -n $chunk ]]; then rm -f -- "$chunk"; fi
          if [[ -n $headers ]]; then rm -f -- "$headers"; fi' EXIT
    trap 'exit 130' INT
    trap 'exit 143' TERM

    mkdir -p -- "${output%/*}" || return 1
    exec 9>>"$output.lock" || return 1
    if ! flock -n 9; then
        log 'waiting for the other transfer to release its lock'
        flock 9 &
        transfer=$!
        result=0
        wait "$transfer" || result=$?
        transfer=''
        (( result == 0 )) || return 1
    fi
    if [[ -e $output || -L $output ]]; then
        if [[ ! -f $output || -L $output ]]; then
            log 'destination must be a regular file'
            return 1
        fi
        identity=$(receipt_identity) || return 1
        if [[ -f $receipt && $(<"$receipt") == "$identity" ]]; then
            log "already verified ($(file_size "$output") bytes)"
            return 0
        fi
        if [[ $expected == - && $checksum == - ]]; then
            expected=$(remote_size) || expected=-
        fi
        if [[ $expected != - || $checksum != - ]] && valid_file "$output"; then
            save_receipt || return 1
            log "verified existing file ($(file_size "$output") bytes)"
            return 0
        fi
        log 'existing destination could not be verified and was preserved'
        return 1
    fi
    if [[ -L $partial || ( -e $partial && ! -f $partial ) ]]; then
        log 'partial destination must be a regular file'
        return 1
    fi
    if [[ -e $partial.aria2 || -L $partial.aria2 ]]; then
        log 'aria2 controls this partial, which was preserved'
        return 1
    fi
    if [[ $expected == - && ( -s $partial || $checksum == - ) ]]; then
        expected=$(remote_size) || expected=-
    fi

    # OMIX regularly closes long responses. Validate each short range before
    # appending any bytes, including usable prefixes of interrupted responses.
    if [[ $relative == guangzhou/* && $expected != - ]]; then
        chunk=$(mktemp -- "$partial.chunk.XXXXXXXX") || return 1
        headers=$(mktemp -- "$partial.headers.XXXXXXXX") || return 1
    fi
    while (( attempt <= attempts )); do
        current=$(file_size "$partial") || return 1
        if [[ $expected != - && $current -eq $expected ]]; then
            transfer_ok=1
            break
        fi
        if [[ $expected != - && $current -gt $expected ]]; then
            log "partial exceeds the expected $expected bytes and was preserved"
            return 1
        fi
        if [[ -n $chunk ]]; then
            end=$((current + 4 * 1024 * 1024 - 1))
            if (( end >= expected )); then end=$((expected - 1)); fi
            : > "$chunk" || return 1
            : > "$headers" || return 1
            request=(--range "$current-$end" --max-filesize "$((end-current+1))"
                     --dump-header "$headers" --output "$chunk" --header 'Accept-Encoding: identity')
        else
            request=(--continue-at - --output "$partial")
        fi
        log "attempt $attempt/$attempts, starting at $current bytes"
        curl "${curl_options[@]}" --speed-limit 1024 --speed-time 90 \
            "${request[@]}" -- "$url" &
        transfer=$!
        watch_transfer &
        watcher=$!
        result=0
        wait "$transfer" || result=$?
        transfer=''
        kill "$watcher" 2>/dev/null || :
        wait "$watcher" 2>/dev/null || :
        watcher=''
        if [[ -n $chunk ]]; then
            bytes=$(file_size "$chunk") || return 1
            if (( bytes > 0 )); then
                range=$(awk '/^HTTP\// { status=$2; r=""; enc="" }
                    tolower($1)=="content-range:" { r=tolower($2) " " $3; sub(/\r$/, "", r) }
                    tolower($1)=="content-encoding:" { enc=tolower($2); sub(/\r$/, "", enc) }
                    END { if (status==206 && (enc=="" || enc=="identity")) print r }' "$headers") || return 1
                if [[ $range != "bytes $current-$end/$expected" ]] || (( bytes > end-current+1 )); then
                    log "unexpected HTTP range for bytes $current-$end; partial preserved"
                    return 1
                fi
                case $result in
                    0|18|28|56)
                        cat -- "$chunk" >> "$partial" || return 1
                        : > "$chunk" || return 1
                        progress
                        if (( result != 0 )); then log "curl $result; retained $bytes bytes, continuing"; fi
                        attempt=1
                        continue ;;
                esac
            elif (( result == 0 )); then
                log 'empty range response'
                result=18
            fi
        else
            progress
        fi
        if [[ -z $chunk ]] && (( result == 0 )); then
            transfer_ok=1
            break
        fi
        if (( result == 33 )); then
            log 'server rejected the requested range and the partial was preserved'
            return 1
        fi
        if [[ -z $chunk && $expected != - ]] && (( $(file_size "$partial") > current )); then
            attempt=1
            continue
        fi
        if (( attempt < attempts )); then
            log "curl exited with status $result, retrying"
            sleep "$((attempt < 5 ? attempt * 2 : 10))"
        fi
        attempt=$((attempt + 1))
    done
    if (( ! transfer_ok )); then
        log 'transfer incomplete, rerun to resume'
        return 1
    fi
    if ! valid_file "$partial"; then
        log 'download failed size, format, or checksum verification and the partial was preserved'
        return 1
    fi
    if ! ln -T -- "$partial" "$output"; then
        log 'could not publish without replacing the destination'
        return 1
    fi
    rm -- "$partial" || return 1
    save_receipt || return 1
    log "ready ($(file_size "$output") bytes)"
}

failed=0
running=''
cancel() {
    trap '' INT TERM
    if [[ -n $running ]]; then
        kill "$running" 2>/dev/null || :
        wait "$running" 2>/dev/null || :
    fi
    exit "$1"
}
trap 'cancel 130' INT
trap 'cancel 143' TERM
for ((index = 1; index <= total; ++index)); do
    i=$((index - 1))
    ( if download "${paths[i]}" "${urls[i]}" "${sizes[i]}" "${checksums[i]}"; then exit 0; else exit "$?"; fi ) &
    running=$!
    result=0
    wait "$running" || result=$?
    running=''
    if (( result != 0 )); then
        failed=$((failed + 1))
    fi
done
printf 'Atlas downloads: %s ready, %s unresolved\n' "$((total - failed))" "$failed" >&2
(( failed == 0 ))
