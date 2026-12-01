#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
manifest=${ATLAS_MANIFEST:-$here/sources.tsv}
root=$(realpath -e -- "${ATLAS_DATA_ROOT:-/mnt/block/embryo}")
scope=${ATLAS_SCOPE:-somite}

fail() { printf '%s\n' "$*" >&2; exit 1; }
check_file() {
    local path=$1 bytes=$2
    [[ -s $path ]] || fail "Dataset is missing: $path. Run download.sh first."
    if [[ $bytes != - && $(stat -c '%s' -- "$path") != "$bytes" ]]; then
        fail "Dataset size does not match the release manifest: $path"
    fi
}

cambridge() (
    (( $# == 0 )) || fail 'Usage: prepare.sh cambridge'
    local entry archive expected destination item
    local -a members=(embryo_counts.tar.gz metadata_cells.csv metadata_genes.csv)
    entry=$(awk -F '\t' '$2=="cambridge" && $3~/\/ExtendedMouseAtlas\.tar\.gz$/ { print $3, $5; n++ } END { if (n != 1) exit 1 }' "$manifest")
    read -r archive expected <<< "$entry"
    archive=$root/$archive
    check_file "$archive" "$expected"
    destination=${archive%/*}/counts_release

    exec 9>"$destination.lock"
    flock 9
    if [[ -d $destination && ! -L $destination ]]; then
        for item in "${members[@]}"; do
            [[ -f $destination/$item && ! -L $destination/$item && -s $destination/$item ]] || fail "Incomplete release: $destination/$item"
        done
        printf 'Cambridge counts and metadata already extracted to %s\n' "$destination" >&2
        return
    fi
    [[ ! -e $destination && ! -L $destination ]] || fail "Output path already exists: $destination"

    atlas_temp=$(mktemp -d -- "${destination}.XXXXXX")
    trap 'rm -rf -- "$atlas_temp"' EXIT
    printf 'Extracting Cambridge counts and metadata from %s\n' "$archive" >&2
    local -a paths=()
    for item in "${members[@]}"; do paths+=("ExtendedMouseAtlas/$item"); done
    tar -xvzf "$archive" -C "$atlas_temp" --no-same-owner --no-same-permissions \
        --strip-components=1 -- "${paths[@]}" >&2
    for item in "${members[@]}"; do
        [[ -f $atlas_temp/$item && ! -L $atlas_temp/$item && -s $atlas_temp/$item ]] || fail "Missing regular archive member: $item"
    done
    mv -T -- "$atlas_temp" "$destination"
    trap - EXIT
    printf 'Cambridge counts and metadata extracted to %s\n' "$destination" >&2
)

guangzhou() {
    local selection study path url bytes checksum stage
    local feature_column=${ATLAS_GUANGZHOU_FEATURE_COLUMN:--}
    [[ $root != *$'\t'* && $root != *$'\n'* && $feature_column != *$'\t'* && $feature_column != *$'\n'* ]] || fail 'Fields cannot contain tabs or newlines.'
    local -a selected_stage=() selected_path=()
    local -A requested=()
    local requested_count=$#
    for stage; do
        [[ $stage =~ ^E[0-9]+\.[0-9]+$ && ! ${requested[$stage]+set} ]] || fail "Invalid or repeated stage: $stage"
        requested[$stage]=1
    done

    while IFS=$'\t' read -r selection study path url bytes checksum; do
        [[ $study == guangzhou && $path == guangzhou/E*.h5ad ]] || continue
        stage=${path##*/}
        stage=${stage%.h5ad}
        if (( requested_count )); then
            [[ ${requested[$stage]+set} ]] || continue
            unset 'requested[$stage]'
        elif [[ $scope == somite && $selection != somite ]]; then
            continue
        fi
        check_file "$root/$path" "$bytes"
        selected_stage+=("$stage")
        selected_path+=("$root/$path")
    done < "$manifest"

    (( ${#requested[@]} == 0 )) || fail "Unknown Guangzhou stage: ${!requested[*]}"
    (( ${#selected_stage[@]} > 0 )) || fail "No Guangzhou stage counts selected from $manifest"
    printf 'study\tspecimen\tstage\tsomites\tassay\tmatrix_path\tfeature_column\n'
    local i
    for i in "${!selected_stage[@]}"; do
        stage=${selected_stage[i]}
        printf 'guangzhou\tstage-%s\t%s\tNA\t10x-whole-cell-counts\t%s\t%s\n' \
            "$stage" "$stage" "${selected_path[i]}" "$feature_column"
    done
}

[[ $scope == somite || $scope == full ]] || fail 'ATLAS_SCOPE must be somite or full.'
case ${1:-} in
    qiu) shift; exec bash "$here/qiu.sh" "$@" ;;
    cambridge) shift; cambridge "$@" ;;
    guangzhou) shift; guangzhou "$@" ;;
    *) fail 'Usage: prepare.sh qiu [embryo_13 ...] | cambridge | guangzhou [E9.0 E9.5 ...]' ;;
esac
