#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
table=$here/qiu_specimens.tsv
data_root=${ATLAS_DATA_ROOT:-/mnt/block/embryo}
mex_root=$(realpath -e -- "${ATLAS_QIU_MEX_ROOT:-$data_root/velocity/embryo_exon_intron_mtx}")
scope=${ATLAS_SCOPE:-somite}
[[ $scope == full || $scope == somite ]] || { echo 'Expected ATLAS_SCOPE=somite or full.' >&2; exit 2; }
[[ $mex_root != *$'\t'* && $mex_root != *$'\n'* ]] || { echo 'A matrix path cannot contain a tab or newline.' >&2; exit 2; }

# The accession table defines the available stages. Explicit IDs select a smaller run.
declare -A wanted=()
for specimen; do
    [[ $specimen =~ ^embryo_[1-9][0-9]*$ && ! ${wanted[$specimen]+set} ]] || {
        echo "Invalid or repeated Qiu embryo ID: $specimen" >&2; exit 2;
    }
    wanted[$specimen]=1
done
rows=()
{
    IFS= read -r header
    while IFS=$'\t' read -r embryo local_day stage somites capture experiment nuclei features; do
        if (( $# )); then
            [[ ${wanted[$embryo]+set} ]] || continue
            unset 'wanted[$embryo]'
        elif [[ $scope == somite ]]; then
            case $stage in E8.75|E9.0|E9.25|E9.5) ;; *) continue ;; esac
        fi
        matrix=$mex_root/$embryo/exon
        [[ -d $matrix ]] || { echo "Missing Qiu exon MEX: $matrix" >&2; exit 1; }
        rows+=("$(printf 'qiu\t%s\t%s\t%s\tnuclear-exon\t%s\t-' "$embryo" "$stage" "$somites" "$matrix")")
    done
} < "$table"
(( ${#wanted[@]} == 0 )) || { echo "Unknown Qiu embryo ID(s): ${!wanted[*]}" >&2; exit 2; }
(( ${#rows[@]} )) || { echo 'No Qiu specimens selected.' >&2; exit 1; }
printf 'study\tspecimen\tstage\tsomites\tassay\tmatrix_path\tfeature_column\n'
printf '%s\n' "${rows[@]}"
