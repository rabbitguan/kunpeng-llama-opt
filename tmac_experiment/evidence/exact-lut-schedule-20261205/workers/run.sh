#!/usr/bin/env bash
set -euo pipefail
s=$(cd -- "$(dirname -- "$0")" && pwd)
p="$s/.."
cpus=$(seq -s, 128 2 190)
export TMAC_Q8_LUT=1 TMAC_STRICT_LUT_NMSE=1
SCREEN_GGUF=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["identity"]["profile"]["model"])' "$p/small/manifest.json")
export SCREEN_GGUF SCREEN_WEIGHT=blk.1.ffn_down.weight
export SCREEN_ACTIVATION="$p/layer-diagnostic/replay-history-mid-native/$SCREEN_WEIGHT.input"
export TMAC_EXACT_CONTIGUOUS=1
export TMAC_KCFG_FILE="$p/small/search_bm256-prefix/lib/kcfg.ini"
for round in 0 1 2; do
    modes=(native w4 w8 w16 w32)
    if (( round % 2 )); then modes=(w32 w16 w8 w4 native); fi
    for mode in "${modes[@]}"; do
        if [[ "$mode" == native ]]; then
            exe="$s/native-captured"
            flag=--bench-native
        else
            exe="$s/workers-captured"
            flag=--bench-tmac
            export TMAC_EXACT_PREP_WORKERS="${mode#w}"
        fi
        stem="$s/r$round-$mode"
        cmd=(numactl --physcpubind="$cpus" --membind=2 "$exe" "$flag" 32 "$stem.bin" --shape 14336 4096 --nine-weights)
        printf 'MODE=%q ' "$mode"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        "${cmd[@]}" > "$stem.jsonl" 2> "$stem.log"
    done
    for mode in "${modes[@]}"; do cmp "$s/r$round-$mode.bin" "$s/r$round-native.bin"; done
done
