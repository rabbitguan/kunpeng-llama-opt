#!/usr/bin/env bash
set -euo pipefail
s=$(cd -- "$(dirname -- "$0")" && pwd)
p="$s/.."
cpus=$(seq -s, 128 2 190)
export TMAC_STRICT_LUT_NMSE=1 TMAC_CHECK_MULTIROW=1 TMAC_TRACE_DISPATCH=1
SCREEN_GGUF=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["identity"]["profile"]["model"])' "$p/small/manifest.json")
export SCREEN_GGUF SCREEN_WEIGHT=blk.1.ffn_down.weight SCREEN_ACTIVATION="$p/lut-n8-reuse-screen/ffn-inputs.bin"
run() {
    local mode=$1 stem=$2
    shift 2
    local exe="$s/reuse-captured" flag=--bench-tmac
    unset TMAC_EXACT_N8_REUSE TMAC_EXACT_N8_PAIRS TMAC_EXACT_N8_SPECIALIZED TMAC_EXACT_N8_SPARSE_WIDE TMAC_EXACT_N8_PAIRED_BYTE TMAC_Q8_LUT
    export TMAC_KCFG_FILE="$p/small/search_bm256-prefix/lib/kcfg.ini" TMAC_EXACT_CONTIGUOUS=1 TMAC_EXACT_PREP_WORKERS=16
    case "$mode" in
        native) exe="$p/lut-n8-reuse-screen/native-captured"; flag=--bench-native ;;
        legacy) exe="$s/legacy-captured"; export TMAC_KCFG_FILE="$p/small/tuned_n8-prefix/lib/kcfg.ini" ;;
        paired_byte) export TMAC_Q8_LUT=1 TMAC_EXACT_N8_REUSE=1 TMAC_EXACT_N8_PAIRS=1 TMAC_EXACT_N8_SPECIALIZED=1 TMAC_EXACT_N8_SPARSE_WIDE=1 TMAC_EXACT_N8_PAIRED_BYTE=1 ;;
        sparse) export TMAC_Q8_LUT=1 TMAC_EXACT_N8_REUSE=1 TMAC_EXACT_N8_PAIRS=1 TMAC_EXACT_N8_SPECIALIZED=1 TMAC_EXACT_N8_SPARSE_WIDE=1 ;;
        specialized) export TMAC_Q8_LUT=1 TMAC_EXACT_N8_REUSE=1 TMAC_EXACT_N8_PAIRS=1 TMAC_EXACT_N8_SPECIALIZED=1 ;;
        pair) export TMAC_Q8_LUT=1 TMAC_EXACT_N8_REUSE=1 TMAC_EXACT_N8_PAIRS=1 ;;
        repeated) export TMAC_Q8_LUT=1 ;;
        reuse) export TMAC_Q8_LUT=1 TMAC_EXACT_N8_REUSE=1 ;;
    esac
    local cmd=(numactl --physcpubind="$cpus" --membind=2 "$exe" "$flag" 32 "$stem.bin" --shape 14336 4096 "$@")
    printf '%s TMAC_KCFG_FILE=%q ' "$mode" "$TMAC_KCFG_FILE"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}" > "$stem.jsonl" 2> "$stem.log"
}
if [[ "${1:-}" == gate ]]; then
    run paired_byte "$s/gate-paired_byte"
    cmp "$s/gate-paired_byte.bin" "$p/lut-n8-reuse-screen/gate-repeated.bin"
    exit
fi
test -s "$s/gate-paired_byte.bin"
cmp "$s/gate-paired_byte.bin" "$p/lut-n8-reuse-screen/gate-repeated.bin"
for round in 0 1 2; do
    modes=(native sparse paired_byte)
    if (( round % 2 )); then modes=(paired_byte sparse native); fi
    for mode in "${modes[@]}"; do run "$mode" "$s/r$round-$mode" --nine-weights; done
    cmp "$s/r$round-paired_byte.bin" "$s/r$round-sparse.bin"
    cmp "$s/r$round-paired_byte.bin" "$s/r$round-native.bin"
done
