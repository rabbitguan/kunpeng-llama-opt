#!/usr/bin/env bash
set -euo pipefail
s=$(cd -- "$(dirname -- "$0")" && pwd)
p="$s/.."
cpus=$(seq -s, 128 2 190)
export TMAC_Q8_LUT=1 TMAC_STRICT_LUT_NMSE=1
SCREEN_GGUF=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["identity"]["profile"]["model"])' "$p/small/manifest.json")
export SCREEN_GGUF SCREEN_WEIGHT=blk.1.ffn_down.weight
export SCREEN_ACTIVATION="$p/layer-diagnostic/replay-history-mid-native/$SCREEN_WEIGHT.input"
for round in 0 1 2; do
    modes=(native cyclic256 contiguous256 cyclic128 contiguous128)
    if (( round % 2 )); then modes=(contiguous128 cyclic128 contiguous256 cyclic256 native); fi
    for mode in "${modes[@]}"; do
        bm=256
        if [[ "$mode" == *128 ]]; then bm=128; fi
        export TMAC_KCFG_FILE="$p/small/search_bm$bm-prefix/lib/kcfg.ini"
        flag=--bench-tmac
        exe="$s/schedule-captured"
        unset TMAC_EXACT_CONTIGUOUS
        if [[ "$mode" == native ]]; then
            flag=--bench-native
            exe="$s/native-captured"
        elif [[ "$mode" == contiguous* ]]; then
            export TMAC_EXACT_CONTIGUOUS=1
        fi
        stem="$s/r$round-$mode"
        cmd=(numactl --physcpubind="$cpus" --membind=2 "$exe" "$flag" 32 "$stem.bin" --shape 14336 4096 --nine-weights)
        printf 'BM=%s CONTIGUOUS=%s ' "$bm" "${TMAC_EXACT_CONTIGUOUS:-0}"
        printf '%q ' "${cmd[@]}"
        printf '\n'
        "${cmd[@]}" > "$stem.jsonl" 2> "$stem.log"
    done
    for mode in "${modes[@]}"; do cmp "$s/r$round-$mode.bin" "$s/r$round-native.bin"; done
done
