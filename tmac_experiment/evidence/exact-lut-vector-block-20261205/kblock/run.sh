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
export TMAC_EXACT_PREP_WORKERS=16
numactl --physcpubind=128 --membind=2 "$s/tile-guard"
for round in 0 1 2; do
    modes=(native neon kblock)
    if (( round % 2 )); then modes=(kblock neon native); fi
    for mode in "${modes[@]}"; do
        flag=--bench-tmac
        case "$mode" in
            native) exe="$s/native-captured"; flag=--bench-native ;;
            neon) exe="$p/lut-workers-screen/workers-captured" ;;
            kblock) exe="$s/kblock-captured" ;;
        esac
        stem="$s/r$round-$mode"
        cmd=(numactl --physcpubind="$cpus" --membind=2 "$exe" "$flag" 32 "$stem.bin" --shape 14336 4096 --nine-weights)
        printf '%q ' "${cmd[@]}"
        printf '\n'
        "${cmd[@]}" > "$stem.jsonl" 2> "$stem.log"
        if [[ "$mode" == kblock ]] && [[ -f "$s/r$round-native.bin" ]]; then cmp "$stem.bin" "$s/r$round-native.bin"; fi
    done
    for mode in "${modes[@]}"; do cmp "$s/r$round-$mode.bin" "$s/r$round-native.bin"; done
done
