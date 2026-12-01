#!/usr/bin/env bash
# Requires Clang 18, jq, h5dump, and sha256sum. Input stays in CELLERATOR_DATA_ROOT.
# The legacy fixture stores /X as valid CSR buffers without modern file-level
# AnnData encodings. Export those buffers with HDF5 tooling and verify pinning.
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../../.." && pwd)"
out="${1:-$(mktemp -d /tmp/predictive-tile-pbmc3k.XXXXXX)}"
manifest="$repo/tests/live/fixture/pbmc3k_quantitative_v1.json"
compiler="${CXX:-clang++-18}"
data_root="${CELLERATOR_DATA_ROOT:-$HOME/data/Cellerator}"
fixture="$data_root/$(jq -er .source.relative_path "$manifest")"
mkdir -p -- "$out"
out="$(cd -- "$out" && pwd)"

verify() {
    local hash
    hash="$(jq -er "$1" "$manifest")"
    printf '%s  %s\n' "$hash" "$2" | sha256sum --check --status
}
verify .source.sha256 "$fixture"
for array in data indices indptr; do
    h5dump -d "/X/$array" -b LE -o "$out/$array.bin" "$fixture" > "$out/$array.txt"
done

sources=(
    bench/geometry/predictive_tile_packing/pbmc3k_pilot.cc
    src/ops/routing/tile_router.cc
    src/geometry/packing/predictive_tiles.cc
    src/geometry/packing/tile_packing_replay.cc
    src/geometry/packing/tile_route_probes.cc
    src/geometry/packing/tile_member_proposals.cc
)
flags=(-std=c++20 -O2 -ffp-contract=off -Wall -Wextra -Werror -Iinclude)
cd -- "$repo"
"$compiler" --version > "$out/compiler.txt"
git rev-parse HEAD > "$out/commit.txt"
"$compiler" "${flags[@]}" -MM -MT pilot "${sources[@]}" > "$out/dependencies.d"
{
    awk '{for (i = 1; i <= NF; ++i) if ($i != "pilot:" && $i != "\\") print $i}' \
        "$out/dependencies.d"
    printf '%s\n' bench/geometry/predictive_tile_packing/run_pbmc3k_pilot.sh \
        tests/live/fixture/pbmc3k_quantitative_v1.json
} | LC_ALL=C sort -u > "$out/dependencies.txt"
mapfile -t dependencies < "$out/dependencies.txt"
sha256sum -- "${dependencies[@]}" > "$out/sources.sha256"
"$compiler" "${flags[@]}" "${sources[@]}" -o "$out/pilot"
"$out/pilot" "$out" > "$out/result.tmp.json"
sha256sum --check --status "$out/sources.sha256"
verify .selection.selected_source_rows_u32le_sha256 "$out/selected_rows.bin"
verify .extracted_csr.indptr_sha256 "$out/selected_offsets.bin"
verify .extracted_csr.indices_sha256 "$out/selected_indices.bin"
verify .extracted_csr.values_sha256 "$out/selected_values.bin"
holdout_sha="$(sha256sum -- "$out/holdout_rows.bin")"
jq -e '
    select(.variants | length == 4) + {
        fixture_sha256: $fixture_sha,
        fixture_manifest: "tests/live/fixture/pbmc3k_quantitative_v1.json",
        heldout_source_rows_u32le_sha256: $holdout_sha,
        scope: "Single masked target on a computational fixture, with one deterministic split. Accuracy only.",
        protocol: {
            normalization: "log1p(10000 * count / sum_of_non_target_counts)",
            baseline: "Greedy Jaccard grouping on training detection support",
            readout: "Frozen ridge regression per acquired tile with a training-mean fallback",
            candidate_tiles: 4
        },
        repository_base: ($commit | rtrimstr("\n")),
        compiler: ($compiler | split("\n")[0]),
        source_sha256: (
            $checksums | split("\n") | map(select(length > 0) | split("  ") | {(.[1]): .[0]}) | add
        )
    }' --arg fixture_sha "$(jq -er .source.sha256 "$manifest")" \
    --arg holdout_sha "${holdout_sha%% *}" \
    --rawfile compiler "$out/compiler.txt" --rawfile commit "$out/commit.txt" \
    --rawfile checksums "$out/sources.sha256" "$out/result.tmp.json" > "$out/result.json"
cat -- "$out/result.json"
printf 'Pilot artifacts in %s\n' "$out" >&2
