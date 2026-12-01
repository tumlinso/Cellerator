#!/bin/sh
# Run from this directory or pass the absolute path to this script.
# Original counts, intermediary RDS files, and frozen fits stay outside git.
set -eu
if [ "$#" -lt 2 ] || [ "$#" -gt 3 ]; then
    echo "Usage: sh run.sh ORIGINAL_FIBROBLASTS.rds NEW_OUTPUT_DIRECTORY [all|single|bank]" >&2
    exit 2
fi
here=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
original=$1
out=$2
phase=${3:-all}
case "$phase" in all|single|bank) ;; *) exit 2 ;; esac
mkdir -p "$out/evidence"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
run_seed() {
    seed=$1
    task=$2
    base=$out
    if [ "$task" = bank ]; then base="$out/bank"; fi
    for pct in 10 02; do
        dir="$base/s${seed}_p${pct}"
        mkdir -p "$dir"
        Rscript --vanilla "$here/fixture.R" "$original" "$dir" "$seed" "0.$pct"
        for arm in "$dir" "$dir/sham"; do
            fit="$arm/fit"
            mkdir -p "$fit"
            if [ "$task" = bank ]; then
                Rscript --vanilla "$here/module_first.R" "$arm/train.rds" "$arm/test_x.rds" "$fit" bank
            else
                Rscript --vanilla "$here/learn.R" "$arm/train.rds" "$arm/test_x.rds" "$fit"
                Rscript --vanilla "$here/baseline.R" "$arm/train.rds" "$arm/test_x.rds" "$fit"
                Rscript --vanilla "$here/module_first.R" "$arm/train.rds" "$arm/test_x.rds" "$fit"
            fi
        done
    done
}
run_phase() {
    task=$1
    shift
    pids=""
    for seed in "$@"; do
        run_seed "$seed" "$task" > "$out/fit-$seed.log" 2>&1 &
        pids="$pids $!"
    done
    failed=0
    for pid in $pids; do
        wait "$pid" || failed=1
    done
    if [ "$failed" != 0 ]; then
        echo "A fit failed. See the seed logs under $out." >&2
        exit 1
    fi
}
if [ "$phase" != bank ]; then
    run_phase single 17317 39119 58403
    Rscript --vanilla "$here/evaluate.R" "$out" "$out/evidence"
    Rscript --vanilla "$here/oracle.R" "$out/evidence/oracle.tsv" \
        "$out/s17317_p10" "$out/s17317_p02" "$out/s39119_p10" \
        "$out/s39119_p02" "$out/s58403_p10" "$out/s58403_p02"
fi
if [ "$phase" != single ]; then
    run_phase bank 27749 46093 70709
    Rscript --vanilla "$here/evaluate_bank.R" "$out/bank" "$out/evidence"
fi
if [ "$phase" = all ]; then
    Rscript --vanilla "$here/readout.R" "$out/evidence"
fi
