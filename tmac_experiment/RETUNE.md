# Kunpeng T-MAC / TVM retuning

本轮实现始于 2026-11-30，本地入口与测试于 2026-12-05 复查。此文件描述源码改造与服务器执行协议。鲲鹏上的新调优、GCC 10 编译、新生成内核正确性及整模型性能均尚未实测。不存在本轮已测得的加速比。

## 版本、旧链路与审计结论

| 项目 | 固定版本 / 证据 |
| --- | --- |
| 本轮模型运行源码 | 官方 llama.cpp `c622f623fca9f0f085eb82f38874d1ab4a1791cd` |
| T-MAC | `7042f8f73330bd083bc1e4bc5ccb3f88a4904aee` |
| TVM | `36b9535ff364c484d04b384555106731049f44cd` |
| T-MAC 原集成 fork | `eb07ecf0172230d58fff5d23a3fd6feebda35065`，本轮不以它作原生基线 |
| LLVM / Clang | 复用 17.0.6，负责 intrinsic LLVM IR、AutoTVM 构建和生成阶段 |
| 最终部署编译器 | 读取官方 baseline `manifest.json` 中的 GCC/G++ 路径、版本和环境，版本不同则停止 |
| Kunpeng `1930182` / Q8 | 留在原实验代码中；本轮不使用其 off 作为 B0 |

源码固定信息见 [config.json](config.json)。新实验默认目录见 [retune.json](retune.json)，模型路径、哈希、编译器及原生 Q4 选择策略读取原官方 baseline。所有结果写入新目录。

已检查固定提交的实际源码包，而非按最新主线文档推断功能。下列路径相对于服务器 T-MAC checkout，通常是 `$HOME/kunpeng-llama-opt/tmac/source`：

- `tools/run_pipeline.py::compile_kernels()`：正常重生成调用 `deploy/compile.py -t`；`--disable_tune` 取消搜索，`--use_prebuilt` 可以直接复制预生成产物。该入口还会清除旧 `tune.log` 目录，不适合作为本轮恢复入口。
- `deploy/compile.py`：先以完整形状建立配置；`-tb` 将配置保留并导出 t1 输出 tile，`-gc` 输出 `kernels.cc`、`kernels.h`、`kcfg.ini`。
- `python/t_mac/ops/base.py::OpCodegen.tuning()`：调用 `GridSearchTuner`，但把 `n_trial` 参数重新赋为 `min(1000, space_size)`。本轮直接调用有限预算 AutoTVM，避开这个预算缺陷。
- `python/t_mac/ops/qgemm.py`：实际 knob 是 `bm`、`bn`、`kfactor`。展开、tensorization 和向量策略写在 schedule/intrinsic 中，没有可任意搜索的独立开关。
- `python/t_mac/model_utils.py::_PRESET_KERNELS`：Llama-3-8B-4bit 四个 preset 全是 N=1。逻辑 M 为输出通道数，生成计算时 M 乘以 bits=4；K 为归约维度；N 为激活行数/token 数。
- `python/t_mac/intrins/tbl.cc`、`lut_ctor.cc` 及对应 Python intrinsic：NEON 查表、表量化和 FP16 输出路径。仅把 LLVM target 加上 SVE 不会自动把 NEON 查表 intrinsic 改为 SVE。
- `python/t_mac/weights.py`：生成布局的权重转换；当前模型 consumer 则由本仓库的 Q4_0 packer 完成同一位平面转换。
- 固定 TVM `python/tvm/autotvm/tuner/index_based_tuner.py`：`GridSearchTuner.load_history()` 是空实现。本轮按原始 record 的配置 index 跳过已测候选。
- 固定 TVM `python/tvm/autotvm/measure/measure_methods.py::run_through_rpc()`：每个候选分配一次输入，计时复用同一份权重；默认不代表九份权重轮换。`repeat > 2` 还会去掉最大/最小 repeat。本轮搜索使用 number=10、repeat=2，保留 API 返回的两个 repeat 均值；最终 GCC 算子复测保存全部单次样本。

原冻结实验由 [kunpeng_baseline.py](../tools/kunpeng_baseline.py) 生成，脚本明确记录 `tuning=disabled_official_fallback`，对应命令没有 `-t`：

```bash
python compile.py -o GENERATED -d kunpeng -tb -gc -da -nt 1 \
    -gs 32 -ags 32 -m llama-3-8b-4bit
```

其平台配置来自 [0001-kunpeng-device.patch](patches/0001-kunpeng-device.patch)：

```text
llvm -device=arm_cpu -mtriple=aarch64-linux-gnu -mattr=+v8.2a,+fullfp16,+fp-armv8,+neon
clang options: -O3 -std=c++17 -march=armv8.2-a+fp16 -mllvm -inline-threshold=10000
```

这证明当时使用命名为 kunpeng 的 NEON/FP16 target，不能据此说它最初针对别的 CPU。固定源码包的 `deploy/tuned/qgemm_lut/tune.log` 和 `preprocessor/tune.log` 均为空，也没有本用户冻结结果对应的搜索记录。因此其默认配置可追溯，历史搜索排名、预算和原始测量 CPU 未知。服务器旧 manifest/log 才能进一步确认当时实际完整命令；不能把另一处带 `-t` 的实验脚本当成该冻结结果确实调优过的证据。

当前服务器是否拥有可测量的完整 AutoTVM 环境，尚未在本轮确认。已有 setup 实现构建 TVM/LLVM 并执行 TVM 和 T-MAC smoke，说明不只是预生成 C++ 所需的 headers；但过去 setup 的通过不等于本轮 AutoTVM 已能运行。新增环境检查会真实测一次 AutoTVM 候选。

## N=1、N>1 与布局

实际模型路径是 [tmac.cpp](../ggml/src/ggml-cpu/tmac/tmac.cpp)，通过 [0003-c622f62-tmac.patch](patches/0003-c622f62-tmac.patch) 接入官方源码。旧模式的 `compute_forward()` 在 row 循环中建表，在 row x tile 任务循环中调用 `qgemm_lut_int8(...,1,...)`，因此多 token 是 repeated N=1。

本轮保持量化规则：Q4_0，权重/激活 group=32，LUT group=4，int8 LUT，FP16 输出，fast aggregation 和 zero point 均关闭。Q4 细粒度 scale 路径保留原 FP16 中间累计和原 bit-plane 合并方式；设置 `aggregation_dtype=int32` 不意味着该路径所有累计都变成 FP32。

四个实际形状为 `[K,M]`：`[14336,4096]`、`[4096,1024]`、`[4096,4096]`、`[4096,14336]`。新增 GGUF 检查使用同一官方提交的 reader，逐项验证 32 层、224 个投影的 Q4_0 类型和形状；不是只相信 preset 名字。

在这些形状和 group=32 下，原有 `kfactor=[8,16]` 中只有 8 合法；原 `bm=[256,128,512,1024,320,640]` 中只有前四项整除扩展 M。N=1/8 时采用原有 bn=8。因此首轮完整可用空间只有四个 BM。没有虚构展开、K-block 或 SVE 内核搜索维度。

本轮真正的 N=8 使用原 GEMM template，显式 `TMAC_MULTIROW` 构建开关启用。运行时把完整的 8 行块传给一个生成的 N=8 consumer，尾部逐行交给 N=1。7 行全部回退；9 行为一个 N=8 加一个 N=1。工作区改为分别连续的 `[rows,K*4]` LUT、`[rows,K/32]` scale/bias；每线程保留输入、8 行 tile 输出和校验 guard，复用 GGML 线程池。

N=1、N=8 的 BM、SIMD 输入/输出宽度、kfactor、group、scale 布局和 tile 数必须一致，生成和运行时都检查，故只保留一份打包权重。N=8 搜索记录保留四个 BM 的测量；本轮部署 N=8 受共享 N=1 打包配置约束，不声称它是独立最优的 prefill 配置。未引入另一套权重副本或跨格式函数指针替换。

N=8 consumer 有独立输出 guard；guard 和详细 trace 用于正确性阶段，在算子正式计时前关闭。模型性能进程不启用详细 trace。trace 记录 rows、kernel_N、hits、tail_N1_hits、fallback、threads；模型门槛要求实际出现 rows=512 且 N=8 hits>0。

当前版本的 Q4_0、多行 template 与这些形状没有已发现的格式性阻塞；真正生成、GCC 10 编译和正确性仍须在服务器验证。本轮不宣称已测过 TVM 生成的 N=8 产物。

## 搜索与同轮比较

[codegen](../tools/kunpeng_tmac_codegen.py) 直接使用固定 T-MAC 的 compute、schedule、intrinsic 和 C++ exporter；只把原有合法 knob 限定为明确、可重放的有限空间。AutoTVM `GridSearchTuner` 的 LocalBuilder/LocalRunner 真正在计算节点测量。搜索线程=32，绑定同一 NUMA 的 32 个物理核；`TVM_BIND_THREADS=0` 防止 TVM 根据全机 CPU 编号重新绑定到别的节点，loader 确认池大小=32。

目标显式为 `armv8.6-a+sve+dotprod+i8mm+fp16`，检查 CPU Features 和实际 `svcntb()==32`，记录 CPU implementer/part、拓扑、SMT、NUMA、cgroup、工具版本。LLVM target 同步标出对应能力，SIMD intrinsic 本身仍为原 NEON 版本。

AutoTVM 搜索后保存所有成功/失败 record。成功候选再导出 C++，以 baseline 指定的 GCC/G++ 编译，用相同 GGML graph 在 32 核、九份独立权重上交错复测三轮，每轮三次 warmup、十个完整 graph 样本。选取三轮 stream 中位数的中位数最低的配置，保留前两名和全部原始记录；最终再独立复测选中完整候选。在线建表、同步、consumer 和输出转换均在图计时内。

| 实现名 | 含义 |
| --- | --- |
| native / B0 | 官方 c622f62，同一旧 baseline 的 auto/4x4 选择策略 |
| frozen / B1 | 原已完成官方实验的部署 C++/header/kcfg，哈希逐个验证 |
| tuned / B2-N1 | 原 T-MAC 生成器 + 鲲鹏 AutoTVM + GCC/九权重重排排名，N=1 |
| current_manual / O1 | 现有配对 NEON + 融合 consumer，保留 frozen 的 BM=256 布局 |
| tuned_n8 / B2-N8 | 可选，真实生成 N=8，与 tuned 共用所选打包参数 |

原生和 T-MAC 都从同一官方提交快照构建，保留旧 4x4 selector patch。CMake 使用 Release、CPU-only、OpenMP on、repack on、BLAS/Kleidiai off、同一 ISA 和 GCC；无新增 fast-math。TVM 只参与离线生成和搜索，部署不链接 TVM runtime，也不调用第二个 TVM 线程池。

旧手工优化绕开 TVM 的部分包括 `fused.h` 的 prepare/consumer 融合、配对 NEON、重新打包及 GGML 任务分配。本轮不把这些同时迁入 B2。tuned 与 current_manual 是两个完整候选比较，不是“某手工优化在新配置上有额外收益”的消融。

后续 O2 中，原 schedule 的 BM/BN 可直接搜索；命名累加器、LUT 加载共享、SVE 查表、输出融合需要修改 C++ intrinsic / tensor intrinsic；K 分块与权重布局必须联合扩展；GGML 多核分配属于 consumer 调度；九权重访存收益还需模型回验。AutoTVM 不会在现有三个 knob 中自动发现这些机制。

## 检查协议和输出

- 算子独立 Q4_0 double 数学参考，retune 使用既有配置的更严格 NMSE<=0.0005，输出有限且 max-abs<=1；旧 runner 默认 0.001 保留，保留线程一致性和已有手工内核 50 项 bitwise/tail 检查。
- 开启 N=8 时检查 1/7/8/9/32 行及其尾部；九权重测试还覆盖 N=8。九份 KV 权重仍可能容纳于 LLC，不能把“九份”统一称为冷内存测试；日志记录实际 buffer 大小。
- 模型检查 FA off/on、prefill7、连续八步 decode、history512/1024、长 history 后八步 decode，共每线程每 FA 19 个 logits 快照。逐步有限、NMSE<=0.001、max-abs<=1；逐步记录 top-1 是否相同。top-1 为报告指标，未私自改变已有强制数值门槛。
- 使用同源码线正确原生模式作模型参考，算子另外有独立数学参考。官方固定源码的 SVE `ggml_vec_dot_f16()` 已使用 FP32 widening 累加；保留该实现。旧环境字段仍按 baseline 传入，不把未被该提交读取的字段当成修复证据。Kunpeng Q8 分支的 F16 修复没有被删除，也没有混进 B0。
- 数值未通过的候选保留错误和指标，不进入模型性能表；其他通过的候选继续。smoke 不做模型验证，不能称为 small/full。
- 正式模型 b/ub=512，FA on，F16 K/V，CPU-only；每个调用保留原来的 `-r 3`。为交错对照，额外进行三轮顺序正/反/正的完整比较，每项共九个原始模型样本，全部保存。
- 输出 `comparison.json`：算子为 `candidate_us_over_reference_us`，小于 1 更好；模型为 `candidate_tps_over_reference_tps`，大于 1 更好。不会自动把微小差异判定为稳定优势。
- 搜索、编译、模型 load+pack 和各 tensor packing 的成本单独记录，均不伪装成吞吐提升。最终 GCC `kernels.cc` 汇编和完整编译命令随包保存，供检查栈访问/冗余复制。

`costs.json` 汇总阶段 wall time、模型 load+pack 和可测的 T-MAC packing；`dispatch-counts.json` 汇总不计时校验中的实际 N=8/尾部命中。

`manifest.json` 含源码提交/本地差异、依赖和编译器版本、库/源码/配置/二进制哈希、target、实际形状和 N、搜索预算、命令、环境哈希、逐阶段状态及失败记录。生成缓存键覆盖源码、工具链、CPU 能力、数值设置、布局和配置。已成功阶段恢复时验证 command/output/log 哈希；输入变化拒绝覆盖。原始 AutoTVM journal 每个候选落盘并 fsync。

最终结果包为 `OUT/retune-results.tar.gz`，包括 manifest、AutoTVM logs/summary、GCC 复测、选中/备选配置、生成源码、trace、门槛结果、汇编、原始测速 JSON 和比较表。`generated-artifacts.tar.gz` 单独保存可离线传输的 N=1/N=8 生成源码和配置。大型 logits `.bin`、算子输出 `.bin`、编译后的可执行文件仍保留在服务器 OUT，manifest 有对应哈希；为控制回传大小，不重复放入结果包。

## 服务器使用

先获取分支源码。无需上传本地 Mac 编译产物；此前服务器的 LLVM/TVM/Python、baseline、模型和 frozen-run 目录继续复用。

```bash
cd /data/home/2300013234/kunpeng-llama-opt/repo

git -c http.proxy=http://127.0.0.1:7890 \
    -c http.version=HTTP/1.1 \
    fetch --progress origin experiment/tmac-kunpeng-retune

git switch --track origin/experiment/tmac-kunpeng-retune
```

若分支已经存在，使用 `git switch experiment/tmac-kunpeng-retune`，再执行：

```bash
git -c http.proxy=http://127.0.0.1:7890 \
    -c http.version=HTTP/1.1 \
    pull --progress --ff-only origin experiment/tmac-kunpeng-retune
```

在已分配的 Crane 计算节点运行；沿用现有 VSCode 作业/计算节点方式，不在登录节点调优。默认 NUMA=2，先查看 `python3 tools/kunpeng_tmac_diagnose.py --inspect-host`；若当前作业/节点条件不同，用 `--numa-node` 指定同一 NUMA 中可用的 32 个物理核。

可先独立检查完整环境（执行真实 LLVM/AutoTVM smoke）：

```bash
python3 tools/kunpeng_tmac_environment.py check \
    --out "$HOME/kunpeng-llama-opt/results/tmac_env_check_$(date +%Y%m%d_%H%M%S)"
```

也可以从原入口调用下列流程：将 `tools/kunpeng_tmac_retune.py` 替换为 `tools/kunpeng_tmac_latest.py retune`。

最低成本先执行一个 BM 候选的生成/搜索/GCC/算子 smoke，包括真实 N=8：

```bash
export TMAC_SMOKE_OUT="$HOME/kunpeng-llama-opt/results/tmac_autotvm_smoke_$(date +%Y%m%d_%H%M%S)"
python3 -u tools/kunpeng_tmac_retune.py smoke \
    --allow-host-change --multirow --out "$TMAC_SMOKE_OUT"
```

smoke 通过后执行 small；默认只调优 FFN-down 和 K/V，32 核，包含热矩阵/九权重/短 decode/history1024，N=8 模式额外包含 pp512：

```bash
export TMAC_SMALL_OUT="$HOME/kunpeng-llama-opt/results/tmac_autotvm_small_$(date +%Y%m%d_%H%M%S)"
python3 -u tools/kunpeng_tmac_retune.py small \
    --allow-host-change --multirow --trials 4 --out "$TMAC_SMALL_OUT"
```

small 通过后 full 扩展全部四个矩阵、1/16/32 核和四个模型场景，可以复用同一环境和兼容的 small 搜索记录，但性能仍在本轮重测：

```bash
export TMAC_FULL_OUT="$HOME/kunpeng-llama-opt/results/tmac_autotvm_full_$(date +%Y%m%d_%H%M%S)"
python3 -u tools/kunpeng_tmac_retune.py full \
    --allow-host-change --multirow --trials 4 \
    --reuse-search "$TMAC_SMALL_OUT" --out "$TMAC_FULL_OUT"
```

中断后保留同一个 OUT，重用原命令并加 `--resume`。不要再执行 `date` 生成另一个目录来恢复。换 host/NUMA 后旧性能不能续算为同轮；应新建 OUT，可用 `--reuse-search OLD_OUT` 恢复兼容的 AutoTVM 记录，并重新进行部署编译和本轮测试。

可拆阶段：对同一 scope、相同参数、同一个 OUT，依次执行 `--stage search`、`--stage tune --resume`、`--stage benchmark --resume`。`tune` 包含 GCC/九权重候选复测和产物导出；`benchmark` 用已选配置构建四/五个候选并跑门槛及性能。`--stage all` 是默认的一键全流程，每个成功子步骤仍有恢复点。单独重打包使用 `--stage export --out OUT`。

默认路径不对时，传 `--baseline`、`--frozen-run`、`--model`、`--tmac-source`、`--python`、`--llvm-root`、`--cache`；模型覆盖路径仍必须匹配官方 baseline 哈希。`--jobs` 控制构建并行数，不改变搜索的 32 个工作线程。

## 缺少依赖时

优先 check，成功则复用。需要构建时用 prepare，失败的旧环境保留，新环境写入 `tmac/tuning-env-v1` 或显式 `--build-root`：

```bash
python3 tools/kunpeng_tmac_environment.py prepare \
    --llvm-root "$HOME/kunpeng-llama-opt/tmac/source/build/clang+llvm-17.0.6-aarch64-linux-gnu" \
    --build-root "$HOME/kunpeng-llama-opt/tmac/tuning-env-v1" \
    --out "$HOME/kunpeng-llama-opt/results/tmac_env_prepare_$(date +%Y%m%d_%H%M%S)"
```

在线 prepare 可下载缺失 Git 对象和 Python 依赖。LLVM 缺失时可加 `--download-llvm` 获取固定 Linux AArch64 17.0.6 包，或传 `--llvm-archive`。不升级系统 GCC，不调用 sudo。已有环境若可用，prepare 不重建。

离线时，在可联网的 Mac 上准备依赖包。`--python-version` 必须匹配服务器 Python，例如 3.10 用 310；该步骤下载 Linux AArch64 wheels，不下载 Mac wheel：

```bash
python3 tools/kunpeng_tmac_environment.py bundle \
    --python-version 310 \
    --out /tmp/tmac-dependencies-for-kunpeng
```

如服务器也缺 LLVM，加 `--download-llvm` 或 `--llvm-archive /PATH/TO/LINUX_AARCH64_LLVM_ARCHIVE`。如果本地有完整、固定提交的源码 checkout，可传 `--source` 从其 Git 对象制作 source bundles，否则脚本通过网络获取精确提交。该步骤没有在本轮实际下载完整 wheel/LLVM 离线包；仅在服务器确实缺依赖时需要运行。

上传输出 `tmac-dependencies.tar.gz`，以及本分支源码（含已随仓库保存的 vendor 源码包），服务器执行：

```bash
python3 tools/kunpeng_tmac_environment.py prepare \
    --offline-bundle "$HOME/tmac-dependencies.tar.gz" \
    --build-root "$HOME/kunpeng-llama-opt/tmac/tuning-env-v1" \
    --out "$HOME/kunpeng-llama-opt/results/tmac_env_offline_$(date +%Y%m%d_%H%M%S)"
```

新环境路径会打印并写入 environment.json。后续 retune 命令增加 `--tmac-source NEW_ROOT/source --python NEW_ROOT/venv/bin/python`，必要时显式 `--llvm-root`。离线包是生成器依赖，不包含目标 GGUF、旧 baseline/frozen 结果或其官方源码 Git 对象；这些仍需保留原服务器目录或一并迁移，缺少时入口会明确报路径错误。

每个流程结束后，把终端打印的 `Return this archive: .../retune-results.tar.gz` 回传；环境失败则回传 `environment-results.tar.gz`。第一次先回传 smoke 包，不应根据 smoke 的算子结果宣称完成模型加速。

## 本地检查及尚未验证的部分

本地检查记录位于 `evidence/retune-local-20261205/`。100 项 Python 测试中 93 项通过、7 项按现有条件跳过（6 项需要旧编译探针环境变量、1 项需要 pkg-config）。Python 入口/参数解析、恢复/哈希拒绝覆盖、日志门槛、候选选择、打包一致性和旧测试在本地验证。新增 C++ 路径在 Apple ARM64 编译。

多行 consumer 的局部执行使用明确的 test-only batch ABI fixture：用已存在的 N=1 数学实现模拟批量 ABI，验证消费者一次传递多行的内存布局和尾部寻址。1/7/8/9/32 行、1/16/32 线程通过独立数学参考并逐字节一致。该替身不进入部署包，不是 TVM 生成的 N=8，不是本轮性能结果。

本地 GCC 15 单独编译新增 backend，以及固定提交的 lookup intrinsic（应用已有的显式 FP16 broadcast 适配）成功；完整 GCC/Mac 构建遇到上游 Accelerate/SDK 兼容错误，旧缓存中的 legacy 生成 C++ 也不能用本轮的精确 intrinsic 适配器处理。此前临时目录已清理，原 C++ 编译和失败日志当前不可重新提供；保留当前 Python 测试原始日志和这一限制，不冒充 GCC 10 验证。服务器实际 AutoTVM、真实生成 N=8、GCC 10 汇编/正确性、FA/长上下文模型门槛及三层性能均待执行。

## Optional TVM submodule status fix

The B2 purity guard ignores worktree/checkout status changes only for configured skipped gitlinks whose parent-tree SHA and gitlink mode match the pinned configuration. A dirty `3rdparty/cnpy` checkout does not require rebuilding TVM. Core source edits, required submodule changes, mode changes and mismatched parent pins remain rejected; skipped status stays visible in the manifest Git diff. The regression suite passes 101 tests with 7 existing skips; a real local Git fixture also checks acceptance and rejection. Server smoke remains pending.

## Virtual environment executable fix

Keep the lexical venv Python executable path when normalizing CLI paths. Resolving `venv/bin/python` to `/usr/bin/python3.9` bypasses the venv and can make installed NumPy unavailable. A regression test creates a real symlinked venv and invokes Python through the parsed CLI argument to verify its prefix. Local tests: 102 total, 95 passed, 7 existing skips. No server result is inferred from this check.
