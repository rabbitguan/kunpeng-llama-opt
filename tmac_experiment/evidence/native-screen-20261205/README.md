# Kunpeng native 4x4 operator screening

The official llama.cpp source is c622f623fca9f0f085eb82f38874d1ab4a1791cd with the baseline 4x4 selector. The runner selector fix is 974a42f. GCC 10.3.1 compiled both candidates with the existing ARMv8.6-A deployment flags. The tests ran on cnkunpengb01, Crane job 39282, NUMA 2, pinned to CPUs 128 through 190 at stride 2.

The static partition prototype assigns adjacent four-column panels to each worker. It applies to dense Q4_0 4x4 FFN-down, K=14336, M=4096, with one activation row. The activation quantizer, barrier, packing and kernel are shared with native. The experiment uses the checked 4x4 snapshot in numerics-4x4, not the modified repository worktree. The patch is experimental evidence.

Three alternating A/B rounds each took ten samples per weight mode after three warmups. Nine packed weights occupy 297271296 bytes. The harness passed its reference and thread consistency checks. The paired output dumps matched byte for byte. The maximum independent-reference NMSE was 1.122e-5 and maximum absolute error was 0.102076.

Hot latency fell from 122.029 us to 86.516 us (1.410x). The nine-weight latency moved from 242.123 us to 240.458 us (1.007x); round ratios were 1.059x, 0.998x and 0.993x. The hot result did not carry to stable gains across rotating weights, so no model correctness or model speed run was launched for this prototype.

The earlier dual-panel GEMV screen is summarized in pair-summary.json. Its nine-weight results were 0.951x for K/V and 1.011x for FFN-down. Both screens are retained as evidence. Full was cancelled and remains disabled.

The server experiment directory is results/tmac-kunpeng-20261205-39282. The static-screen scripts assume that layout and use existing small/native-build and numerics-4x4 artifacts. Copy the scripts into a fresh sibling folder before replaying to preserve the original logs. The tar archive on the server additionally contains correctness output dumps and per-invocation diagnostic logs.
