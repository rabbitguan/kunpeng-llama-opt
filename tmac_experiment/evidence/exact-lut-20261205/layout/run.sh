#!/usr/bin/env bash
set -euo pipefail
s=$(cd -- "$(dirname -- "$0")" && pwd)
p="$s/.."
cpus=$(seq -s, 128 2 190)
export TMAC_Q8_LUT=1 TMAC_STRICT_LUT_NMSE=1
export TMAC_KCFG_FILE="$p/small/search_bm256-prefix/lib/kcfg.ini"
SCREEN_GGUF=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["identity"]["profile"]["model"])' "$p/small/manifest.json")
export SCREEN_GGUF SCREEN_WEIGHT SCREEN_ACTIVATION
numactl --physcpubind=128 --membind=2 "$s/tile-guard"
for round in 0 1 2; do
    modes=(native prep layout)
    if (( round % 2 )); then modes=(layout prep native); fi
    for shape in '14336 4096' '4096 1024'; do
        read -r k m <<< "$shape"
        if [[ "$k" == 14336 ]]; then
            SCREEN_WEIGHT=blk.1.ffn_down.weight
            SCREEN_ACTIVATION="$p/layer-diagnostic/replay-history-mid-native/$SCREEN_WEIGHT.input"
        else
            SCREEN_WEIGHT=blk.0.attn_v.weight
            SCREEN_ACTIVATION="$p/layer-diagnostic/replay-early-native/$SCREEN_WEIGHT.input"
        fi
        for mode in "${modes[@]}"; do
            flag=--bench-tmac
            if [[ "$mode" == native ]]; then flag=--bench-native; fi
            stem="$s/r$round-$mode-$k-$m"
            cmd=(numactl --physcpubind="$cpus" --membind=2 "$s/$mode-captured" "$flag" 32 "$stem.bin" --shape "$k" "$m" --nine-weights)
            printf 'SCREEN_WEIGHT=%q SCREEN_ACTIVATION=%q ' "$SCREEN_WEIGHT" "$SCREEN_ACTIVATION"
            printf '%q ' "${cmd[@]}"
            printf '\n'
            "${cmd[@]}" > "$stem.jsonl" 2> "$stem.log"
        done
        cmp "$s/r$round-layout-$k-$m.bin" "$s/r$round-prep-$k-$m.bin"
        cmp "$s/r$round-layout-$k-$m.bin" "$s/r$round-native-$k-$m.bin"
    done
done
