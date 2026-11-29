# Independent Q4 T-MAC and Q8 single-token switches

This branch adds an isolated combination on Kunpeng llama.cpp. It does not replace the official c622f62 experiment or change its results. Both runtime features are off by default. Set their environment variables before model loading and CPU initialization; use a new process to change a mode.

| Component | Source |
| --- | --- |
| Existing experiment branch | `experiment/tmac-baseline`, `f93b364900acd8f3743446ed0c755bd3ae6bcc29` |
| Independent repository import | `main`, `a51a2d229b457f8556b9f1a57f0f20837b4f4aec` |
| Actual official source used by that experiment | `c622f623fca9f0f085eb82f38874d1ab4a1791cd` |
| Kunpeng source used by the combination | `19301823317204053afc705845b5b6e8a7b05b9b` |
| Imported Q8 performance change | `b965265cf0938f2b0d0cc2da49efc9cf49270a80` |
| Imported FP16 attention correction | `5a9525efadcdaefc4c7f9d6b2a0359bf36a77eec` |

The two development histories have no common ancestor. The existing repository started from an independent llama.cpp import, while the Q8 experiment descends from Kunpeng. The actual official c622f62 matmul already invokes direct vector-dot chunks without the Kunpeng `spack` path, and its F16 dot paths widen accumulation. Copying the Q8 bypass there would not reproduce the original experiment's optimization. This combination instead keeps Kunpeng's dispatch and imports the T-MAC extra-buffer interface into that source version.

`q8-single-token-and-fp16.patch` is the diff of the two CPU source files and two correctness harnesses between Kunpeng 1930182 and Q8 5a9525e. The intermediate benchmark/diagnostic scripts are not imported. Those four files match that Q8 commit byte-for-byte before the combination's additional dispatch hook is applied. All modes include the FP16 attention correction: F16 KV storage remains, KQ uses FP32 accumulation, and precise/strided F16 matmuls avoid the unsuitable packed path. This correction is not a performance switch.

## Runtime modes

| Mode | `GGML_TMAC` | `GGML_Q8_0_SINGLE_TOKEN_DOT` | Behavior |
| --- | --- | --- | --- |
| off | 0 | 0 | Kunpeng paths with the numerical correction |
| tmac | 1 | 0 | Eligible Q4_0 weights use T-MAC; Q8_0 retains Kunpeng dispatch |
| q8 | 0 | 1 | Q8_0 single-column matmul uses direct dot; Q4_0 retains Kunpeng dispatch |
| both | 1 | 1 | The two features dispatch independently by weight type |

The Q8 variable also accepts `trace` to select direct dot and log its first execution. Multi-column Q8 input retains `spack`. Q4 T-MAC uses the existing frozen configuration, excludes embedding/output weights, and falls back for unsupported shapes/layouts. The default T-MAC consumer is the validated paired NEON implementation with cyclic task assignment; `--consumer fused` selects ordinary fusion. The currently experimental contiguous assignment is not enabled in this combination.

A pure Q4 model does not acquire the Q8 experiment's acceleration by enabling both switches. A pure Q8 model does not use this Q4 T-MAC implementation. Mixed quantization can select each eligible tensor's path, but a model-level benefit requires new measurements. The reported Q8 1.37-3.25x result belongs to the earlier Qwen experiment and must not be attributed to this combination or multiplied by a T-MAC ratio. The `off` mode is not the official c622f62 baseline.

The useful shared design lesson is to specialize single-column execution and avoid unnecessary packing. T-MAC already has a one-row consumer and packs weights outside inference; its remaining LUT preparation, synchronization and consumption costs differ from the Q8 `spack` bypass. Multirow T-MAC still lacks the native baseline's efficient multirow GEMM behavior. The Q8 change does not fix that by itself. Its FP16 attention correction must also not be confused with changing T-MAC's per-group FP16 arithmetic contract.

## Optional second-round candidates

Two additional runtime variables default to their previous behavior:

| Variable | Default | Candidate |
| --- | --- | --- |
| `GGML_Q8_0_GEMV_ROWS` | 1 | 4: share one activation load across four Q8 output rows when direct dot is enabled |
| `GGML_TMAC_PREFILL_NATIVE` | 0 | 1: use the existing CPU_AARCH64 consumer for eligible multi-token Q4 operations when T-MAC is enabled |

The Q8 candidate keeps FP32 accumulators, original Q8 weights, activation quantization and the two-block accumulation order. Its SVE path requires 32-byte vectors. A NEON/DOTPROD path supports local checking. K must be a positive multiple of 64; unsupported K/vector widths and incomplete output groups retain the original single-output dot. Multi-column Q8 matmul retains `spack`. The four-output leaf has an independent 50-case gate for signed/zero/extreme scales, signed bytes, multiple K values, padded row strides, input immutability and output canaries. On the server it also compares against the existing vector-dot function. The existing graph test covers an odd output count and multi-column control. These are numerical gates, not performance claims.

The Q4 candidate uses T-MAC only for one-token operations. For more than one token, it delegates both workspace sizing and computation to the existing CPU_AARCH64 traits using a private operator descriptor. The shared graph and operator are not mutated. Each eligible weight owns one additional native-packed tensor, created during loading and refreshed on tensor writes; buffer clears also clear this copy. Original raw readback and T-MAC packing remain intact. The native tensor/context/buffer have explicit lifetimes and are freed with their owning T-MAC traits. This adds roughly one native quantized copy of the eligible weights; actual per-model allocation is recorded in model dispatch results. It is a hybrid strategy, not a faster pure T-MAC prefill kernel.

Add `--optimize` to validate seven modes: the previous four plus `tmac_hybrid` (T-MAC + native prefill), `q8_gemv` (direct Q8 + four-output GEMV), and `optimized` (both candidates). The runner checks the additional GEMV trace and every hybrid operation's row-dependent consumer. Native prefill logs `kernel_N=0` to distinguish delegation from a T-MAC generated kernel. Full Q4 operator output must match ordinary T-MAC for one row and native for 7/32 rows; independent Q8 switches must preserve those bytes. Model checks retain all nine fixed-token steps and both flash-attention settings. Existing NMSE limits remain unchanged. The archived header hashes and optional object disassembly identify the actual candidate implementation.

After all selected model checks finish, `--benchmark` measures the saved pp512/pp2048/tg128/tg128_d1024 protocol. It first adds a flash-attention-on correctness context with 1024 history tokens, prefilling in two 512-token chunks before the same nine-step check. This exercises both native prefill at full microbatch size and single-token consumption after a longer history. Use `--cases` for an explicit throughput subset. Timing uses the same executable, CPU/memory binding, compiler, models, F16 KV, flash attention on, batch/ubatch sizes and repetition count for every mode. Trace logging is disabled during Q8 timing. Mode order rotates between cases. Dispatch from the model checks selects three relevant modes for a pure Q4 or pure Q8 model; mixed models retain all enabled modes. Raw samples, summary and ratios against corrected Kunpeng `off` are archived. Neither these ratios nor the hybrid result replace an official c622f62 comparison. Missing short or long-context results prevent timing. A numerical gate failure excludes that mode from all timing for the affected model, across all selected thread counts; independent passing modes and the other model can still be measured. The runner records every failed context in `model_gate_failures`, records exclusions in `benchmark_excluded_modes`, and retains an overall failure status and nonzero exit code. Partial benchmark results use `benchmark_status=passed_modes_only`. Ratios against an excluded previous mode are `null`; no failing mode is timed to obtain that ratio. Dispatch, malformed-output, build and protocol errors still stop execution. The NMSE threshold remains unchanged.

## Prepare and validate on the server

Use a separate checkout of `experiment/tmac-q8-switches`. Keep the running c622f62 experiment checkout on its current branch. The `--kunpeng-source` repository only needs to contain the exact 1930182 object; its current branch, local patches and 53a1915 server checkout are left untouched. No Q8 experiment branch or network download is required on the server.

```bash
OUT="/data/home/2300013234/kunpeng-llama-opt/results/tmac_q8_combo_$(date +%Y%m%d_%H%M%S)"

python3 -u tools/kunpeng_tmac_q8.py \
    --kunpeng-source /data/home/2300013234/llama-ab/llama-CPP \
    --run /data/home/2300013234/kunpeng-llama-opt/results/tmac_latest_20261122_191535 \
    --allow-host-change \
    --numa-node 2 \
    --optimize \
    --benchmark \
    --threads 32 \
    --model /data/home/2300013234/kunpeng-llm/models/Meta-Llama-3-8B-Instruct-Q4_0.gguf \
    --model "$HOME/llama-ab/models/qwen2.5-1.5b-instruct-q8_0.gguf" \
    --out "$OUT"
```

The builder archives the pinned Kunpeng commit into a new source tree, applies the Q8 correction and integrates the existing T-MAC backend using the older traits header and registry name. It reuses checksum-verified generated kernels, configuration and INIReader from the completed T-MAC run. It does not regenerate kernels or modify either original repository. The saved compiler and explicit ISA are retained. The source/header hashes, source versions, patches, build settings and current NUMA binding are recorded. `combined.patch` can be applied directly to a clean Kunpeng 1930182 tree; generated T-MAC dependencies still need the supplied CMake wrapper/configuration.

The same built binary supports all four runtime modes. Checks include the 50-case T-MAC numerical gate, the original F16 attention range/stride/mask test, Q8 single- and multi-column correctness with expected trace selection in all four modes, and Q4 full operator checks with 1/7/32 rows at 32 workers and a single-thread reference. Q4 outputs must be byte-identical when only the Q8 switch changes. These are separate operator graphs, not validation of an arbitrary mixed-quantization model. Without `--model`, successful status is `operators_pass_models_pending`; do not treat that as model validation or a performance result.

Add one or more `--model /absolute/path/model.gguf` arguments to run the adapted fixed-text model harness for each GGUF. It checks a prefill and eight fixed-token decode steps for each mode, with F16 KV and flash attention both on and off. Default thread counts are 1,16,32; `--threads 32` selects a first model smoke. All outputs must be finite, and every step must meet NMSE <= 0.001 against the corrected Kunpeng `off` mode. Maximum absolute differences and top-1 agreement are recorded. This combination smoke is separate from the c622f62 nine-stage protocol and is not perplexity evaluation. Throughput requires the explicit `--benchmark` option and starts for a model/mode only after these checks and its additional 1024-history context pass.

The Q8 model path above and official Q8 baseline at `$HOME/llama-ab/baseline-llama-q8` were supplied by the user. That baseline also pins c622f62, but its historical timings are not reused here. Wait for the ongoing c622f62 test to finish before starting checks on the same cores.

For manual throughput after model validation, use the same built executable and settings while changing only the switches:

```bash
TMAC_BIND_CPUS=$(python3 -c 'import json,sys; print(",".join(map(str,json.load(open(sys.argv[1]))["profile"]["cpus"])))' "$OUT/manifest.json")
TMAC_BIND_NODE=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["profile"]["node"])' "$OUT/manifest.json")

GGML_TMAC=1 GGML_Q8_0_SINGLE_TOKEN_DOT=1 GGML_FUSED_CPP_SDPA=1 \
    GGML_TMAC_PREFILL_NATIVE=1 GGML_Q8_0_GEMV_ROWS=4 \
    OMP_NUM_THREADS=32 OMP_DYNAMIC=FALSE \
    numactl --physcpubind="$TMAC_BIND_CPUS" --membind="$TMAC_BIND_NODE" \
    "$OUT/build/bin/llama-bench" -m /absolute/path/model.gguf \
    -ngl 0 -t 32 -b 512 -ub 512 -ctk f16 -ctv f16 \
    -fa 1 -mmp 1 -p 0 -n 128 -d 1024 -r 3 -o json
```

Apply the same NUMA CPU/memory binding recorded in `manifest.json` to every performance mode. Use Kunpeng CLI syntax as shown; it differs from the official baseline. The compiled default T-MAC configuration points to the prepared prefix; `TMAC_KCFG_FILE` can override it. Preserve the output directory while using these binaries.

Return `$OUT/combined-logs.tar.gz`, including on failure. It contains build/check logs, patches, metadata and any model logits. Identical logits are stored as internal tar hard links to reduce archive size; standard tar and Python `extractfile` retain every named output. It excludes source/build trees, model weights and generated kernel payloads. `--prepare-only` writes the sources, dependencies and patches without executing ARM code; its status is `prepared_pending_build`.

## Local evidence and pending work

The first combined server run on b04 NUMA 2 with GCC 10 passes the kernel/operator gates and both models' 32-thread fixed-token checks in all four original modes, with flash attention on and off. Q4 logits are byte-identical when only the Q8 switch changes, and Q8 logits are byte-identical when only T-MAC changes. Maximum NMSE is 0.00063056 for Llama Q4 and 0.00070289 for Qwen Q8. Q4 top-1 agreement is 9/9 and Q8 is 8/9 in the applicable changed modes. This establishes the tested combination's dispatch and numerical behavior, without an end-to-end speed claim.

The second-round source preparation and combined-patch reverse checks pass locally. The new hybrid adapter compiles in both half-storage modes, the four-output NEON leaf passes its 50-case independent numerical check, and GCC 15 generates the SVE candidate with register-resident accumulators and no stack accesses in its K loop. Python tests cover both new modes, wrong/missing dispatch markers, hybrid output selection, failed logits preserving independent model checks, benchmark exclusion, relevant-mode selection and saved timing settings. Real candidate model performance remains a server gate.

The Kunpeng source contains SVE code that includes Linux `sys/prctl.h`; a local SVE engine build stops at that unavailable macOS header. The original four-mode combination passed on the server. The second server archive builds the updated engine with GCC 10, passes the 50-case four-output GEMV gate, the 50-case T-MAC gate, the F16 attention gate and every switch/operator check. Q4 hybrid model checks pass with both flash-attention settings; its 1024-history maximum NMSE is 0.00092486 with 9/9 top-1 agreement. The hybrid allocates 3,925,868,544 extra native-weight bytes for this Llama model. The unchanged pure T-MAC path fails the new long-context check (maximum NMSE 0.00103165, three steps above 0.001, 8/9 top-1). The previous fail-fast runner stopped before Q8 model checks or any timing; the hybrid long-context results were recovered from the saved logits. This motivates completing independent checks and excluding failing modes, rather than increasing the numerical tolerance. Q8 candidate model validation and all candidate throughput measurements remain pending. No speedup is claimed for the new candidates before those results arrive.
