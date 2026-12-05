# 鲲鹏 T-MAC / TVM 实验交接

更新日期：2026-12-05。本文用于让服务器上的新 Codex 接手，不要求读取上一段完整聊天。请先读本文件，再读 [RETUNE.md](RETUNE.md)、适用的 AGENTS.md 和实际源码。发现本文与当前源码、manifest 或服务器日志不一致时，记录差异，以可核实的证据为准。

## 1. 我想解决什么问题

我之前复现过 T-MAC，相比当时的 llama.cpp 基线有提升。但把对照改成已经测过的官方 c622f62，冻结 T-MAC 在 Llama-3-8B-Instruct Q4_0 上明显落后。最初整模型结果中，prefill 吞吐约为同轮 native 的 0.39-0.60 倍，decode 约为 0.72-0.89 倍。这是历史结果，不能拿来充当本轮重测。

我关心的是：为什么论文能比当时的上游快，而现在复现慢？可能包括原生基线进步、生成/调优配置、硬件适配、集成方式和访存行为。不要直接断言是 llama.cpp 接口过时，也不要直接断言 preset 原本针对别的 CPU。要先查固定提交的源码、实际生成参数、布局与调用 trace。

我提过论文 §5.5 的 TM-base 消融作为线索：有硬件查表指令不等于完整的高效实现，表量化、分块、布局和打包等也可能重要。这是研究线索；如要引用具体论文数字，应查原文，不能只把聊天转述当作已经复核的证据。

当前优先级已经调整：先在真实鲲鹏上跑通原版 T-MAC 的完整 TVM / AutoTVM 生成与搜索流程，建立经过平台适配的 B2，再考虑把自己的手工优化逐项放进生成器。不要继续只改冻结 C++，也不要假设 AutoTVM 一定能追平 native。

## 2. 本轮任务和顺序

首个模型只做 Llama-3-8B-Instruct Q4_0，暂不扩大量化格式。

1. 恢复可执行本地工具，确认实际 hostname 和项目路径。
2. 核查现有 TVM、LLVM、Python 环境，优先复用，不替换系统依赖。
3. 在计算节点执行少量真实 AutoTVM 候选，完成生成、GCC 编译和算子 smoke。
4. smoke 通过再做 small：优先 FFN-down 和 K/V、32 核，覆盖热矩阵、九份权重轮换、短 decode 和 history1024；开启多行时增加多行算子和 pp512。
5. 再做 full：全部四个目标形状、1/16/32 核、pp512/pp2048/tg128/tg128_d1024。
6. 分别回答 tuned 比 frozen 如何、比 native 如何、比 current_manual 如何，以及算子收益是否延续到整模型。

N=1 重新调优和 N>1 接入必须分开验证。N>1 要真实调用批量 GEMM，而不是把 repeated N=1 换个名字。旧路径保留，新路径显式启用。

## 3. 两条源码线不要混

| 用途 | 固定提交 |
| --- | --- |
| 本轮官方 native / 模型框架 | llama.cpp `c622f623fca9f0f085eb82f38874d1ab4a1791cd` |
| T-MAC 源码 | `7042f8f73330bd083bc1e4bc5ccb3f88a4904aee` |
| TVM 源码 | `36b9535ff364c484d04b384555106731049f44cd` |
| T-MAC 原集成 fork | `eb07ecf0172230d58fff5d23a3fd6feebda35065` |
| 另一条 Kunpeng / Q8 实验上游 | `19301823317204053afc705845b5b6e8a7b05b9b` |
| 原 Q8 直接点积性能修改 | `b965265cf0938f2b0d0cc2da49efc9cf49270a80` |
| 原 Q8 / F16 注意力修复最终提交 | `5a9525efadcdaefc4c7f9d6b2a0359bf36a77eec` |

仓库 main 是独立导入的旧版本，不能看到 main 就说它是实际官方基线。实验 checkout、生成器、模型框架也不是同一件事。读 manifest 和 runner 的源码准备过程确认实际版本。

Q8 工作主要绕过 Kunpeng spack 的单列打包，用直接 dot 处理 Q8_0 decode，并保留 F16 KV、改进 KQ 的 FP32 累加。历史 1.37-3.25 倍收益属于此前 Qwen / Kunpeng 对照，不是官方 c622f62 的收益。官方该提交已经走直接 dot，不能照搬一个不存在的 spack 绕过分支。详情见 [combined/README.md](combined/README.md)。Q8 及其正确性修复保留，但不是这轮主线，不要同时迁入 B2。

## 4. 已排查到什么程度

- 冻结实验实际采用 `disabled_official_fallback`，不能把它称为已经充分调优的最优 T-MAC。命名为 kunpeng 的旧 target 是 ARMv8.2 + NEON/FP16；这不证明其最初针对别的 CPU。
- 固定 Llama preset 四种形状的 N 都是 1；旧 consumer 的多 token 路径逐行建表，再执行 row x tile 的 N=1 消费循环。
- 当前固定生成器本身支持 N>1；主要问题是本次 preset、配置和模型调用是否真正连上。
- 手工做过 prepare/consumer 融合、输出转换融合、权重重排、双行描述、配对 NEON、显式累加器、SVE256、K 分块、预取和任务分配等尝试。部分热算子有收益；九权重轮换与整模型没有形成稳定超过官方基线的证据。失败或无收益的尝试不要删掉。
- 曾发现 NUMA 0 的 SMT 兄弟线程持续繁忙，导致测试受到干扰。后来选择空闲 NUMA；这不是认定负载属于哪个用户的证据，也不能假设当前节点的 NUMA 2 永远空闲。
- 曾在 b04 实测 SVE 宽度为 32 bytes。当前机器需要重新核查，不能直接把旧硬件快照当成本次测量。
- GCC 10 生成代码的冗余复制、栈访问也是线索。LLVM 搜索成绩不能代替最终 GCC 部署实测。
- 组合实验中有长 history 的 T-MAC 模式超过 NMSE 门槛。必须保留失败，不能提高门槛后继续宣称加速。

以上是已有证据和研究线索，不是已经定位了唯一根因。历史细节和实测数据先查本仓库 README、原始结果 manifest/日志；不要引用找不到的数字。

## 5. 新代码已实现什么，哪些还没运行

本地实现已提交在 `experiment/tmac-kunpeng-retune`：

- `2901541dd`：有限预算 AutoTVM、导出、GCC 复测、同轮多候选、N=8 consumer、恢复和归档入口。
- `09d631ba9`：只允许配置中已列为 skipped 的可选 TVM gitlink 工作区状态变化；修复 cnpy 被误拦。仍拒绝核心源码、必需子模块、模式或父树 pin 不匹配的修改。
- `c3e93b33f`：保留 `venv/bin/python` 的符号链接路径，不再 resolve 成 `/usr/bin/python3.9`，避免丢失 venv 包。

入口/源码：

- `tools/kunpeng_tmac_latest.py retune ...`：已有入口的转发。
- `tools/kunpeng_tmac_retune.py`：smoke/small/full 和 search/tune/benchmark/export 阶段、恢复、同轮对照及归档。
- `tools/kunpeng_tmac_codegen.py`：调用固定 T-MAC compute/schedule/intrinsic/exporter，真实 AutoTVM LocalBuilder/LocalRunner。
- `tools/kunpeng_tmac_environment.py`：检查/复用环境、独立目录 prepare、离线依赖 bundle。
- `tmac_experiment/latest/`：CMake、独立算子参考、模型 logits、C++ GGUF 元数据检查。
- `ggml/src/ggml-cpu/tmac/tmac.cpp`、`fused.h` 及 `0003-c622f62-tmac.patch`：实际 consumer、pack 和官方源码集成。
- `tmac_experiment/retune.json`、`config.json`：默认路径和固定依赖/量化配置。

当前 N=1/8 使用原有合法 BM=256/128/512/1024、bn=8、kfactor=8。首轮支持的有限空间就是这些参数；不是搜索全部可能的循环/向量机制。N=8 搜索也有记录，但部署与 N=1 共用所选 BM/打包参数，这是约束，不应称为独立最优的 prefill 配置。LUT 仍在线生成，生成的 tile 为 t1，部署复用 GGML 线程池，不链接 TVM runtime。

本地 Python 回归测试最新 102 项，95 通过、7 项因现有探针/依赖条件跳过。此前本地还做过 C++ 编译及 test-only 批量 ABI 替身检查；它不是真正 TVM 生成的 N=8，也不是鲲鹏性能证据，临时原始 C++ 日志已不在。

**本轮服务器至今没有完成 AutoTVM 搜索、GCC 10 新产物验证、模型门槛或性能对照。不要把“本地实现完成”写成“服务器复现成功”。**

## 6. 当前服务器、路径与最近阻塞

最近节点：`cnkunpengb01`。历史节点 b04/b08 只作上下文；开始工作先执行 hostname、pwd、git status，不假设会话仍在旧节点。

| 项目 | 服务器路径 |
| --- | --- |
| 当前仓库 | `/data/home/2300013234/kunpeng-llama-opt/repo` |
| 官方 Q4 baseline | `$HOME/llama-ab/baseline-llama-4x4-isa` |
| 原 basic T-MAC 结果 | `$HOME/kunpeng-llama-opt/results/basic_baseline_20261116_000601` |
| 已完成的官方冻结 T-MAC run | `$HOME/kunpeng-llama-opt/results/tmac_latest_20261122_191535` |
| T-MAC checkout | `$HOME/kunpeng-llama-opt/tmac/source` |
| Python venv | `$HOME/kunpeng-llama-opt/tmac/venv/bin/python` |
| LLVM/Clang 17.0.6 | `$HOME/kunpeng-llama-opt/tmac/source/build/clang+llvm-17.0.6-aarch64-linux-gnu` |
| Llama Q4_0 GGUF | `$HOME/kunpeng-llm/models/Meta-Llama-3-8B-Instruct-Q4_0.gguf` |
| 官方 Q8 baseline | `$HOME/llama-ab/baseline-llama-q8` |
| Qwen Q8_0 GGUF | `$HOME/llama-ab/models/qwen2.5-1.5b-instruct-q8_0.gguf` |

服务器仓库最近显示未提交改动：`ggml/src/ggml-cpu/repack.cpp`、`tools/llama-bench/llama-bench.cpp`。先保留和核查，不执行 reset/clean，不为了切分支丢掉这些改动。项目本地还有用户文档/历史输出，不要批量加入新提交。

最近错误链：

1. 7890 代理未启动导致 fetch 失败，旧脚本不认识 retune 子命令。这是代码未更新，不是 TVM 失败。
2. 用离线 Git bundle 成功获得 2901541dd。
3. 被可选 `3rdparty/cnpy` 状态误拦，已获得 09d631ba9 修复。
4. 旧 runner 把 Python symlink resolve 成系统解释器，出现 NumPy 缺失；c3e93b33f 已在远端，但尚无服务器获取并成功重跑的证据。先核对，不直接向系统 Python 安装 NumPy。
5. Codex 单个 ARM64 可执行文件安装成功、device-auth 登录成功；普通启动缺完整 package，`--no-daemon` 后仍缺 `codex-code-mode-host`，所以新 agent 目前没有执行本地工具的能力，也还没读取文件或跑 smoke。先恢复完整工具包/可工作的 IDE 扩展。

`libtinfo.so.6: no version information available` 当时是伴随警告，真正使 Python 退出的是 NumPy 导入失败。不要据此升级系统 libtinfo。

## 7. 代理和使用习惯

用户使用学校平台里浏览器打开的 VS Code。不要默认这是 Mac 桌面 Remote-SSH。官方 Codex 扩展能否安装和执行，应按平台版本、扩展市场及 Linux ARM64 组件实际检查，不保证一个 UI 登录就意味着工具可用。先让 agent 执行 hostname/pwd，确认真的在服务器项目里。

最近代理已在 b01 测试 GitHub HTTP 200：

- mihomo：`$HOME/apps/mihomo/mihomo`
- 配置目录：`$HOME/.config/mihomo`
- HTTP 端口：`127.0.0.1:7890`
- `http_proxy`/`https_proxy`：`http://127.0.0.1:7890`
- `all_proxy`：`socks5h://127.0.0.1:7890`
- `no_proxy`：`localhost,127.0.0.1,::1`

新节点要检查本节点进程和监听端口。终端中的 export 不保证已经运行的 VS Code 扩展宿主会继承这些变量。不要把代理订阅、配置内容或登录凭证写进报告、Git 或聊天。

Git 获取/更新优先沿用：

```bash
git -c http.proxy=http://127.0.0.1:7890 \
    -c http.version=HTTP/1.1 \
    pull --progress --ff-only origin experiment/tmac-kunpeng-retune
```

如果更新因未提交修改或分叉而失败，先检查和保存，不强制覆盖。网络不可用时可以用 bundle；不要为源码传输替换编译器。

用户不想每一步都被询问确认，也不想手工执行大量零散命令。已授权常规修改、检查和在自己的 fork 提交推送；仍需遵守实际适用权限、保护现有数据。不要向上游自动发 PR。后续以“先实际做可恢复的工作，再清楚报告结果”为主。

## 8. 正式对照与不可放宽的条件

- B0/native：官方 c622f62，保留原生内核选择策略，尤其旧 baseline 的 4x4 patch。
- B1/frozen：旧冻结产物在同一官方框架上重新测。
- B2/tuned：原版 T-MAC + 鲲鹏 AutoTVM；N=1 和 N=8 分别报告。
- O1/current_manual：已有手工候选，独立完整实现。
- O2：未来再把人工机制迁入生成器，在同一调优配置上做开关消融。

不能把 B2/O1 的整体差异叫作某个手工优化的额外贡献，也不能把 Kunpeng off 当官方 B0。

同轮、同机、同模型、同输入、同编译器/ISA、同 NUMA 和线程；CPU-only、batch/ubatch=512、正式性能 FA on、F16 K/V、每项保留三次原始样本。现 runner 为交错对照做三轮，每轮 `-r 3`，共九个模型样本；如协议调整，单独记录，不能与旧三次结果混称完全相同。

独立数学参考、尾部/越界、线程一致性和已有 max-abs 门槛不能删。模型覆盖 FA on/off、history1024、连续 decode，每步有限，NMSE<=0.001、max-abs<=1，并记录 top-1。新 runner 算子采用更严格 NMSE<=0.0005。失败模式留档，不进入正式模型性能表；其余通过模式可以继续。

必须有三层回验：热矩阵、九权重轮换、整模型。九份小 KV 权重未必超过 LLC，要报告实际工作集，不把所有 stream 测试叫作冷内存。AutoTVM 固定权重 timing 有热缓存倾向，保存候选并按部署协议重测，不只取搜索器第一名或最快样本。

在线建表/同步/输出写入算进推理；离线搜索、load、pack 单独报告。配置/源码/产物/库和工具版本要留哈希；恢复不能误用旧配置，成功数据不得静默覆盖。

## 9. 接手后立即做什么

先解决 Codex 工具不可用，执行一次真实文件读取或 hostname/pwd；只会聊天而不能执行命令时，不要假装开始实验。

确认工作区、分支、未提交修改，安全获取本文及 c3e93b33f 修复。读 RETUNE.md 后运行当前 smoke，优先复用现有依赖：

```bash
python3 -u tools/kunpeng_tmac_latest.py retune smoke \
    --allow-host-change --numa-node 2 --multirow \
    --out "$HOME/kunpeng-llama-opt/results/tmac_smoke_$(date +%Y%m%d_%H%M%S)"
```

NUMA 2 是此前命令的选择，不是当前空闲保证。核查实际分配和 SMT 负载，必要时换 NUMA 并记录。测试须在 Crane 分配的计算节点执行，不在登录节点长时间调优。

smoke 失败时直接查实际日志并修复可确认的问题，不反复只让我搬日志。优先完成一条真实流程，不同时升级 TVM、换编译器和改量化。smoke 通过后才扩大 small/full，参数和恢复见 RETUNE.md。

每轮结束更新本文件及短状态记录：当前提交/输出目录、已执行命令、通过/失败的门槛、得到的数据、尚未验证项、下一步命令。原始日志、manifest、tuning records、配置和机器可读表完整保留。未来新会话先读这些记录，避免靠聊天记忆接力。
