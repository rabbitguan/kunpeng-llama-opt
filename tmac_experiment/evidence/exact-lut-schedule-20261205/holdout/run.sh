#!/usr/bin/env bash
set -euo pipefail
s=$(cd -- "$(dirname -- "$0")" && pwd)
p="$s/.."
export TMAC_Q8_LUT=1 TMAC_STRICT_LUT_NMSE=1 TMAC_EXACT_CONTIGUOUS=1 TMAC_EXACT_PREP_WORKERS=16
export TMAC_KCFG_FILE="$p/small/search_bm256-prefix/lib/kcfg.ini"
SCREEN_GGUF=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["identity"]["profile"]["model"])' "$p/small/manifest.json")
export SCREEN_GGUF SCREEN_WEIGHT SCREEN_ACTIVATION
for round in 0 1 2; do
    modes=(native candidate)
    if (( round % 2 )); then modes=(candidate native); fi
    for capture in short history; do
        if [[ "$capture" == short ]]; then
            SCREEN_WEIGHT=blk.3.ffn_down.weight
        else
            SCREEN_WEIGHT=blk.4.ffn_down.weight
        fi
        SCREEN_ACTIVATION="$p/layer-diagnostic/replay-$capture-mid-native/$SCREEN_WEIGHT.input"
        for threads in 16 32; do
            cpus=$(seq -s, 128 2 "$((126 + 2 * threads))")
            for mode in "${modes[@]}"; do
                flag=--bench-native
                exe="$p/lut-workers-screen/native-captured"
                if [[ "$mode" == candidate ]]; then
                    flag=--bench-tmac
                    exe="$p/lut-workers-screen/workers-captured"
                fi
                stem="$s/r$round-$capture-t$threads-$mode"
                cmd=(numactl --physcpubind="$cpus" --membind=2 "$exe" "$flag" "$threads" "$stem.bin" --shape 14336 4096 --nine-weights)
                printf 'SCREEN_WEIGHT=%q SCREEN_ACTIVATION=%q ' "$SCREEN_WEIGHT" "$SCREEN_ACTIVATION"
                printf '%q ' "${cmd[@]}"
                printf '\n'
                "${cmd[@]}" > "$stem.jsonl" 2> "$stem.log"
            done
            cmp "$s/r$round-$capture-t$threads-native.bin" "$s/r$round-$capture-t$threads-candidate.bin"
        done
    done
done
