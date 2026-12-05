#!/usr/bin/env bash
set -euo pipefail
s=$(cd -- "$(dirname -- "$0")" && pwd)
n="$s/../numerics-4x4"
cpus=$(seq -s, 128 2 190)
export TMAC_Q8_LUT=1 TMAC_STRICT_LUT_NMSE=1
export TMAC_KCFG_FILE="$s/../small/tuned-prefix/lib/kcfg.ini"
numactl --physcpubind=128 --membind=2 "$s/tile-guard"
for round in 0 1 2; do
    modes=(native exact compact)
    if (( round % 2 )); then modes=(compact exact native); fi
    for shape in '14336 4096' '4096 1024'; do
        read -r k m <<< "$shape"
        for mode in "${modes[@]}"; do
            case "$mode" in
                native) exe="$n/native-operator"; flag=--bench-native ;;
                exact) exe="$n/q8_lut-operator"; flag=--bench-tmac ;;
                compact) exe="$s/compact-operator"; flag=--bench-tmac ;;
            esac
            stem="$s/r$round-$mode-$k-$m"
            cmd=(numactl --physcpubind="$cpus" --membind=2 "$exe" "$flag" 32 "$stem.bin" --shape "$k" "$m" --nine-weights)
            printf '%q ' "${cmd[@]}"
            printf '\n'
            "${cmd[@]}" > "$stem.jsonl" 2> "$stem.log"
        done
        cmp "$s/r$round-compact-$k-$m.bin" "$s/r$round-exact-$k-$m.bin"
    done
done
