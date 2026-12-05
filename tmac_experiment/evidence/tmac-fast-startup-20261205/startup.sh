#!/usr/bin/env bash
set -euo pipefail
s=$(cd -- "$(dirname -- "$0")" && pwd)
p="$s/.."
cpus=$(seq -s, 128 2 190)
model=$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["identity"]["profile"]["model"])' "$p/small/manifest.json")
export OMP_NUM_THREADS=32 OMP_DYNAMIC=FALSE OMP_PROC_BIND=FALSE
unset OMP_PLACES GOMP_CPU_AFFINITY TMAC_TRACE_DISPATCH
export GGML_FUSED_CPP_SDPA=1 TMAC_Q8_LUT=1 TMAC_TRACE_PACK=1 TMAC_KCFG_FILE="$p/small/search_bm256-prefix/lib/kcfg.ini"
for pair in 'native 0' 'fast 0' 'generic 0' 'fast 1' 'native 1' 'native 2' 'fast 2'; do
    read -r mode i <<< "$pair"
    exe="$s/$mode-bench"
    if [[ "$mode" == native ]]; then exe="$p/numerics-4x4/native-bench"; fi
    tag="$s/start-$mode-$i"
    cmd=(timeout 230 numactl --physcpubind="$cpus" --membind=2 "$exe"
        -m "$model" -ngl 0 -fa on -ctk f16 -ctv f16 -b 512 -ub 512 -t 32
        -lm mmap -p 0 -n 1 -d 0 -r 1 --no-warmup -o json)
    printf '%q ' "${cmd[@]}"
    printf '\n'
    "${cmd[@]}" > "$tag.json" 2> "$tag.log"
done
