#!/usr/bin/env bash
set -euo pipefail
s=$(cd -- "$(dirname -- "$0")" && pwd)
n="$s/../numerics-4x4"
cpus=$(seq -s, 128 2 190)
for round in 0 1 2; do
    modes=(native static)
    if (( round % 2 )); then modes=(static native); fi
    for shape in '14336 4096'; do
        read -r k m <<< "$shape"
        for mode in "${modes[@]}"; do
            exe="$n/native-operator"
            if [[ "$mode" == static ]]; then exe="$s/static-operator"; fi
            stem="$s/static-r$round-$mode-$k-$m"
            cmd=(numactl --physcpubind="$cpus" --membind=2 "$exe" --bench-native 32 "$stem.bin" --shape "$k" "$m" --nine-weights)
            printf '%q ' "${cmd[@]}"
            printf '\n'
            "${cmd[@]}" > "$stem.jsonl" 2> "$stem.log"
        done
        cmp "$s/static-r$round-native-$k-$m.bin" "$s/static-r$round-static-$k-$m.bin"
    done
done
