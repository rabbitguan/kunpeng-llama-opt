#!/usr/bin/env python3
"""Build independent Q4 T-MAC and Q8 single-token switches on pinned Kunpeng llama.cpp."""
import argparse
import array
import difflib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import traceback

import kunpeng_tmac_latest as latest

ROOT = Path(__file__).resolve().parents[1]
BASE = "19301823317204053afc705845b5b6e8a7b05b9b"
Q8_COMMIT = "5a9525efadcdaefc4c7f9d6b2a0359bf36a77eec"
Q8_PATCH = ROOT / "tmac_experiment/combined/q8-single-token-and-fp16.patch"
MODES = {"off": ("0", "0"), "tmac": ("1", "0"), "q8": ("0", "trace"), "both": ("1", "trace")}
TRACE = "ggml-cpu: Q8_0 single-token dot path selected"
GEMV_TRACE = "ggml-cpu: Q8_0 four-output GEMV selected"


def modes(optimized=False):
    result = dict(MODES)
    if optimized:
        result.update(tmac_hybrid=("1", "0"), q8_gemv=("0", "trace"), optimized=("1", "trace"))
    return result


def mode_env(env, name, setting):
    tmac, dot = setting
    return dict(env, GGML_TMAC=tmac, GGML_Q8_0_SINGLE_TOKEN_DOT=dot,
        GGML_TMAC_PREFILL_NATIVE="1" if name in ("tmac_hybrid", "optimized") else "0",
        GGML_Q8_0_GEMV_ROWS="4" if name in ("q8_gemv", "optimized") else "1")


def replace_once(source, anchor, replacement):
    if source.count(anchor) != 1:
        raise ValueError(f"Unsupported Kunpeng integration anchor: {anchor!r}")
    return source.replace(anchor, replacement)


def backend_source(consumer):
    source = (ROOT / "ggml/src/ggml-cpu/tmac/tmac.cpp").read_text()
    if consumer == "neon16":
        source = latest.paired_backend_source(source, "neon16")
    elif consumer != "fused":
        raise ValueError("Unsupported T-MAC consumer")
    source = replace_once(source, '#include "traits.h"', '#include "ggml-cpu-traits.h"')
    source = replace_once(source, '#include "tmac.h"', '#include "tmac.h"\n#include "hybrid.h"')
    source = replace_once(source, "    config c;\n", "    config c;\n    ggml_tmac::native_prefill prefill;\n")
    source = replace_once(source, "        GGML_ASSERT(n_threads > 0);\n",
        "        if (prefill.selected(op)) return prefill.work_size(n_threads, op, size);\n        GGML_ASSERT(n_threads > 0);\n")
    source = replace_once(source, "        const auto * weight = op->src[0];\n",
        '        if (prefill.selected(op)) {\n'
        '            const bool ok = prefill.compute(params, op);\n'
        '            GGML_ASSERT(ok);\n'
        '            if (params->ith == 0 && !(logged.fetch_or(2) & 2)) {\n'
        '                GGML_LOG_INFO("tmac: compute tensor=%s rows=%lld threads=%d kernel_N=0 consumer=native_prefill buffer=CPU_AARCH64\\n", op->src[0]->name, (long long) op->src[1]->ne[1], params->nth);\n'
        '            }\n'
        '            return ok;\n'
        '        }\n'
        '        const auto * weight = op->src[0];\n')
    source = replace_once(source, "    pack(t, traits->c, weights, scales);\n",
        "    pack(t, traits->c, weights, scales);\n    traits->prefill.set(t, data, size);\n")
    source = replace_once(source, "    ggml_backend_buffer_clear(context(buffer)->raw, value);\n",
        "    ggml_backend_buffer_clear(context(buffer)->raw, value);\n"
        "    for (auto & tensor : context(buffer)->tensors) tensor->prefill.clear(value);\n")
    return replace_once(source, "ggml_backend_buffer_type_t ggml_backend_cpu_tmac_buffer_type() {\n",
                        "ggml_backend_buffer_type_t ggml_backend_cpu_tmac_buffer_type() {\n"
                        '    const char * enabled = std::getenv("GGML_TMAC");\n'
                        '    if (!enabled || std::strcmp(enabled, "1")) return nullptr;\n')


def gemv_source(source):
    source = replace_once(source, '#include "ggml-cpu-traits.h"\n', '#include "ggml-cpu-traits.h"\n#include "q8-gemv.h"\n')
    source = replace_once(source, "static bool q8_0_single_token_dot = false;\n",
        "static bool q8_0_single_token_dot = false;\nstatic bool q8_0_gemv_rows4 = false;\n")
    source = replace_once(source, '        const char * q8_0_dot = getenv("GGML_Q8_0_SINGLE_TOKEN_DOT");\n',
        '        const char * gemv_rows = getenv("GGML_Q8_0_GEMV_ROWS");\n'
        '        q8_0_gemv_rows4 = gemv_rows && strcmp(gemv_rows, "4") == 0;\n'
        '        const char * q8_0_dot = getenv("GGML_Q8_0_SINGLE_TOKEN_DOT");\n')
    call = "                ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, 1, ir0_start, ir0_end, ir1_start, ir1_end);\n"
    replacement = (
        '                int64_t row = ir0_start;\n'
        '                if (q8_0_gemv_rows4 && ir1_start == 0 && ir1_end == 1) {\n'
        '                    const void * activation = src1->type == vec_dot_type ? src1->data : params->wdata;\n'
        '                    for (; row + 4 <= ir0_end; row += 4) {\n'
        '                        if (!ggml_q8_gemv4(ne00, (float *) dst->data + row, (const char *) src0->data + row * nb01, nb01, activation)) break;\n'
        '                    }\n'
        '                    if (row > ir0_start && q8_0_single_token_dot_trace) {\n'
        '                        static atomic_flag reported_gemv = ATOMIC_FLAG_INIT;\n'
        '                        if (!atomic_flag_test_and_set(&reported_gemv)) GGML_LOG_INFO("ggml-cpu: Q8_0 four-output GEMV selected\\n");\n'
        '                    }\n'
        '                }\n'
        '                if (row < ir0_end) ggml_compute_forward_mul_mat_one_chunk(params, dst, src0->type, 1, row, ir0_end, ir1_start, ir1_end);\n')
    return replace_once(source, call, replacement)


def hybrid_dispatch(log, threads=None, consumer="neon16"):
    coverage = latest.dispatch(log)
    text = log.read_text(errors="replace")
    if threads is not None and not re.search(rf"tmac: compute .* threads={threads}\b", text):
        raise ValueError("Hybrid thread count was not observed")
    for line in re.findall(r"tmac: compute tensor=[^\n]+", text):
        rows = re.search(r"\brows=(\d+)\b", line)
        if not rows:
            raise ValueError("Missing hybrid row evidence")
        native = int(rows[1]) > 1
        if native:
            valid = "consumer=native_prefill" in line and "buffer=CPU_AARCH64" in line
        else:
            valid = "consumer=fused" in line and (consumer != "neon16" or "neon_outputs=16" in line)
        if not valid:
            raise ValueError("Hybrid selected the wrong consumer")
    return coverage


def history_source(source):
    source = replace_once(source, "[--kv-f32]\\n", "[--kv-f32] [--history1024]\\n")
    source = replace_once(source, "    bool kv_f32 = false;\n", "    bool kv_f32 = false;\n    bool history1024 = false;\n")
    source = replace_once(source, '        } else if (std::strcmp(argv[i], "--kv-f32") == 0) {\n',
        '        } else if (std::strcmp(argv[i], "--history1024") == 0) {\n'
        '            history1024 = true;\n'
        '        } else if (std::strcmp(argv[i], "--kv-f32") == 0) {\n')
    source = replace_once(source, "    params.n_ctx = params.n_batch = params.n_ubatch = 512;\n",
        "    params.n_ctx = history1024 ? 2048 : 512;\n    params.n_batch = params.n_ubatch = 512;\n")
    return replace_once(source, "    for (int i = 0; i <= decode_steps; ++i) {\n",
        '    if (history1024) {\n'
        '        std::array<llama_token, 1024> history{};\n'
        '        for (size_t i = 0; i < history.size(); ++i) history[i] = tokens[i % prompt];\n'
        '        for (int offset = 0; offset < 1024; offset += 512) {\n'
        '            if (llama_decode(ctx.get(), llama_batch_get_one(history.data() + offset, 512)) != 0) return 1;\n'
        '        }\n'
        '    }\n'
        '    for (int i = 0; i <= decode_steps; ++i) {\n')


def integrate(tree, consumer):
    paths = ["ggml/CMakeLists.txt", "ggml/src/ggml-cpu/CMakeLists.txt", "ggml/src/ggml-cpu/ggml-cpu.cpp", "ggml/src/ggml-cpu/ggml-cpu.c", "tests/test-q8-single-token-logits.cpp"]
    original = {name: (tree / name).read_text() for name in paths}
    top = replace_once(original[paths[0]], "option(GGML_CPU_HBM", 'option(GGML_TMAC "ggml: build the runtime-switchable Q4_0 T-MAC path" OFF)\noption(GGML_CPU_HBM')
    (tree / paths[0]).write_text(top)
    cpu = replace_once(original[paths[1]], "    if (APPLE AND GGML_ACCELERATE)\n",
        '    if (GGML_TMAC)\n'
        '        if (NOT GGML_SYSTEM_ARCH STREQUAL "ARM")\n'
        '            message(FATAL_ERROR "T-MAC requires ARM64 FP16 kernels")\n'
        '        endif()\n'
        '        find_package(TMAC REQUIRED CONFIG)\n'
        '        list(APPEND GGML_CPU_SOURCES ggml-cpu/tmac/tmac.cpp ${TMAC_KERNELS_SOURCE})\n'
        '        target_link_libraries(${GGML_CPU_NAME} PRIVATE t_mac_no_tvm)\n'
        '        target_compile_definitions(${GGML_CPU_NAME} PRIVATE GGML_USE_TMAC)\n'
        '    endif()\n\n'
        '    if (APPLE AND GGML_ACCELERATE)\n')
    (tree / paths[1]).write_text(cpu)
    registry = replace_once(original[paths[2]], '#include "ggml-cpu-traits.h"\n',
        '#include "ggml-cpu-traits.h"\n#ifdef GGML_USE_TMAC\n#include "tmac/tmac.h"\n#endif\n')
    registry = replace_once(registry, "        std::vector<ggml_backend_buffer_type_t> bufts;\n",
        '        std::vector<ggml_backend_buffer_type_t> bufts;\n'
        '#ifdef GGML_USE_TMAC\n'
        '        if (auto * tmac = ggml_backend_cpu_tmac_buffer_type()) bufts.push_back(tmac);\n'
        '#endif\n')
    (tree / paths[2]).write_text(registry)
    (tree / paths[3]).write_text(gemv_source(original[paths[3]]))
    (tree / paths[4]).write_text(history_source(original[paths[4]]))
    folder = tree / "ggml/src/ggml-cpu/tmac"
    folder.mkdir()
    (folder / "tmac.cpp").write_text(backend_source(consumer))
    for name in ("tmac.h", "fused.h"):
        shutil.copy2(ROOT / "ggml/src/ggml-cpu/tmac" / name, folder / name)
    shutil.copy2(ROOT / "tmac_experiment/combined/hybrid.h", folder / "hybrid.h")
    shutil.copy2(ROOT / "tmac_experiment/combined/q8-gemv.h", tree / "ggml/src/ggml-cpu/q8-gemv.h")
    check = (ROOT / "tmac_experiment/latest/check.cpp").read_text()
    (tree / "tmac-combined-check.cpp").write_text(replace_once(check, '"CPU_REPACK"', '"CPU_AARCH64"'))
    shutil.copy2(ROOT / "tmac_experiment/combined/q8-gemv-check.cpp", tree / "q8-gemv-check.cpp")
    names = paths + ["ggml/src/ggml-cpu/tmac/" + name for name in ("tmac.cpp", "tmac.h", "fused.h", "hybrid.h")] + ["tmac-combined-check.cpp", "ggml/src/ggml-cpu/q8-gemv.h", "q8-gemv-check.cpp"]
    return "".join("".join(difflib.unified_diff(original.get(name, "").splitlines(keepends=True),
        (tree / name).read_text().splitlines(keepends=True), fromfile="a/" + name if name in original else "/dev/null", tofile="b/" + name)) for name in names)


def prepare(args, frozen):
    out = args.out
    out.mkdir(parents=True)
    manifest = {"status": "preparing", "base_commit": BASE, "q8_source_commit": Q8_COMMIT,
        "tmac_branch_commit": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
        "q8_patch_sha256": latest.digest(Q8_PATCH), "tmac_consumer": args.consumer,
        "switches": {"GGML_TMAC": "Q4_0 only, 0/1", "GGML_Q8_0_SINGLE_TOKEN_DOT": "Q8_0 single column only, 0/1/trace",
            "GGML_TMAC_PREFILL_NATIVE": "native Q4 prefill, extra packed weight copy, 0/1",
            "GGML_Q8_0_GEMV_ROWS": "four-output Q8 single-column candidate, 1/4"},
        "fp16_attention_fix": "always enabled in every mode", "completed_tmac_run": str(args.run),
        "official_baseline_commit": latest.PIN, "official_baseline_results_reused": False}
    latest.write(out / "manifest.json", manifest)
    subprocess.run(["git", "-C", args.kunpeng_source, "cat-file", "-e", BASE + "^{commit}"], check=True)
    tree = out / "source"
    tree.mkdir()
    archive = out / "source.tar"
    env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(out))
    latest.run(["git", "-C", args.kunpeng_source, "archive", "--format=tar", "--output", archive, BASE], out / "prepare.log")
    latest.run(["tar", "-xf", archive, "-C", tree], out / "prepare.log")
    archive.unlink()
    latest.run(["git", "apply", Q8_PATCH], out / "prepare.log", cwd=tree, env=env)
    integration = integrate(tree, args.consumer)
    (out / "tmac-kunpeng.patch").write_text(integration)
    changed = sorted(set(re.findall(r"^\+\+\+ b/(.+)$", Q8_PATCH.read_text() + integration, re.MULTILINE)))
    tracked = set(subprocess.check_output(["git", "-C", args.kunpeng_source, "ls-tree", "-r", "--name-only", BASE], text=True).splitlines())
    patches = []
    for name in changed:
        original = subprocess.check_output(["git", "-C", args.kunpeng_source, "show", BASE + ":" + name], text=True) if name in tracked else ""
        patches.append("".join(difflib.unified_diff(original.splitlines(keepends=True), (tree / name).read_text().splitlines(keepends=True),
            fromfile="a/" + name if name in tracked else "/dev/null", tofile="b/" + name)))
    (out / "combined.patch").write_text("".join(patches))
    prefix = out / "tmac-prefix"
    (prefix / "include/t-mac").mkdir(parents=True)
    (prefix / "lib/cmake/t-mac").mkdir(parents=True)
    hashes = {"lib/kernels.cc": frozen["compiled_kernel_sha256"],
              "include/t-mac/kernels.h": frozen["generated_sha256"]["kernels.h"],
              "lib/kcfg.ini": frozen["generated_sha256"]["kcfg.ini"],
              "include/t-mac/INIReader.h": frozen["inireader_sha256"]}
    for name, expected in hashes.items():
        source = args.run / "tmac-prefix" / name
        if latest.digest(source) != expected:
            raise ValueError(f"Frozen T-MAC dependency changed: {name}")
        shutil.copy2(source, prefix / name)
    (prefix / "lib/cmake/t-mac/TMACConfig.cmake").write_text(latest.tmac_package_config())
    manifest.update(status="prepared_pending_build", dependency_sha256=hashes,
        combined_patch_sha256=latest.digest(out / "combined.patch"),
        tmac_backend_sha256=latest.digest(tree / "ggml/src/ggml-cpu/tmac/tmac.cpp"),
        fused_header_sha256=latest.digest(tree / "ggml/src/ggml-cpu/tmac/fused.h"),
        q8_gemv_header_sha256=latest.digest(tree / "ggml/src/ggml-cpu/q8-gemv.h"),
        hybrid_header_sha256=latest.digest(tree / "ggml/src/ggml-cpu/tmac/hybrid.h"))
    latest.write(out / "manifest.json", manifest)
    return manifest


def logits_comparison(reference, actual):
    values = []
    for path in (reference, actual):
        data = array.array("f")
        data.frombytes(path.read_bytes())
        if not data or len(data) % 9 or not all(map(math.isfinite, data)):
            raise ValueError(f"Invalid nine-step model logits: {path}")
        values.append(data)
    a, b = values
    if len(a) != len(b):
        raise ValueError("Model logits dimensions differ")
    width = len(a) // 9
    rows = []
    for step in range(9):
        x, y = a[step * width:(step + 1) * width], b[step * width:(step + 1) * width]
        error = math.fsum((u - v) ** 2 for u, v in zip(x, y))
        norm = math.fsum(u * u for u in x)
        nmse = error / norm if norm else (0 if not error else math.inf)
        rows.append({"step": step, "nmse": nmse if math.isfinite(nmse) else None,
            "max_abs": max(abs(u - v) for u, v in zip(x, y)), "top1_match": x.index(max(x)) == y.index(max(y)),
            "status": "pass" if nmse <= 0.001 else "failed"})
    return rows


def build_and_check(args, frozen, manifest):
    optimized = getattr(args, "optimize", False)
    selected_modes = modes(optimized)
    profile = latest.execution_profile(frozen["profile"], args.allow_host_change, args.numa_node)
    manifest.update(profile=profile, baseline_profile=frozen["profile"], optimization_candidates=optimized,
        runtime_modes=list(selected_modes), model_threads=args.threads)
    latest.write(args.out / "manifest.json", manifest)
    env = os.environ.copy()
    for key, value in profile["toolchain"]["env"].items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    env.update(TMAC_KCFG_FILE=str(args.out / "tmac-prefix/lib/kcfg.ini"), TVM_NUM_THREADS="1",
               OMP_DYNAMIC="FALSE", OMP_NUM_THREADS="32", GGML_FUSED_CPP_SDPA="1", GIT_CEILING_DIRECTORIES=str(args.out))
    flags = ["-DCMAKE_BUILD_TYPE=Release", "-DBUILD_SHARED_LIBS=OFF", "-DCMAKE_EXPORT_COMPILE_COMMANDS=ON",
             "-DGGML_TMAC=ON", "-DGGML_NATIVE=OFF", f"-DGGML_CPU_ARM_ARCH={profile['arm_arch']}",
             "-DGGML_CPU_KLEIDIAI=OFF", "-DGGML_CPU_AARCH64=ON", "-DGGML_OPENMP=ON",
             "-DGGML_BLAS=OFF", "-DGGML_CCACHE=OFF", "-DLLAMA_CURL=OFF",
             f"-DLLAMA_SOURCE={args.out / 'source'}", *latest.tmac_package_flags(args.out / "tmac-prefix")]
    for key in ("CMAKE_C_COMPILER", "CMAKE_CXX_COMPILER"):
        compiler = profile["toolchain"][key]
        if subprocess.check_output([compiler, "--version"], text=True).splitlines()[0] != profile["toolchain"][key + "_version"]:
            raise ValueError(f"Compiler changed: {key}")
        flags.append(f"-D{key}={compiler}")
    build = args.out / "build"
    print(f"Building combined engine; log: {args.out / 'build.log'}", flush=True)
    latest.run(["cmake", "-S", ROOT / "tmac_experiment/combined", "-B", build, *flags], args.out / "build.log", env=env)
    latest.run(["cmake", "--build", build, "--target", "llama-bench", "tmac-fused-check", "tmac-combined-check",
                "test-sdpa-f16q80-opt", "test-q8-single-token-logits", "q8-gemv-check", "--parallel", args.jobs], args.out / "build.log", env=env)
    objdump = shutil.which("objdump")
    if objdump and optimized:
        for name in ("ggml-cpu.c.o", "tmac.cpp.o"):
            for index, path in enumerate(build.rglob(name)):
                try:
                    latest.run([objdump, "-d", path], args.out / f"{name}-{index}-assembly.log", env=env)
                except (OSError, subprocess.CalledProcessError):
                    pass
    manifest["compiled_half_storage"] = latest.compiled_half_storage(build / "CMakeCache.txt")
    prefix = ["numactl", "--physcpubind=" + ",".join(map(str, profile["cpus"])), f"--membind={profile['node']}"]
    latest.run([*prefix, build / "tmac-fused-check"], args.out / "fused-check.log", env=env, output=args.out / "fused-check.json")
    if json.loads((args.out / "fused-check.json").read_text()) != {"status": "pass", "cases": 50, "bitwise_equal": True}:
        raise ValueError("Fused kernel gate failed")
    latest.run([*prefix, build / "test-sdpa-f16q80-opt", "--f16-attention-range"], args.out / "attention-range.log", env=env)
    if optimized:
        latest.run([*prefix, build / "q8-gemv-check"], args.out / "q8-gemv-check.log", env=env, output=args.out / "q8-gemv-check.json")
        if json.loads((args.out / "q8-gemv-check.json").read_text()) != {"status": "pass", "cases": 50, "outputs": 4}:
            raise ValueError("Four-output GEMV gate failed")
    for name, setting in selected_modes.items():
        tmac, dot = setting
        current = mode_env(env, name, setting)
        print(f"Checking switches: {name}", flush=True)
        q8_log = args.out / (name + "-q8.log")
        latest.run([*prefix, build / "test-sdpa-f16q80-opt", "--q8-single-token"], q8_log, env=current)
        if (TRACE in q8_log.read_text(errors="replace")) != (dot == "trace"):
            raise ValueError(f"Q8 dispatch mismatch: {name}")
        if (GEMV_TRACE in q8_log.read_text(errors="replace")) != (current["GGML_Q8_0_GEMV_ROWS"] == "4"):
            raise ValueError(f"Four-output GEMV dispatch mismatch: {name}")
        output = args.out / (name + "-q4.bin")
        log = args.out / (name + "-q4.log")
        latest.run([*prefix, build / "tmac-combined-check", "--bench-tmac" if tmac == "1" else "--bench-native", "32", output],
                   log, env=current, output=args.out / (name + "-q4.jsonl"))
        if tmac == "1":
            if current["GGML_TMAC_PREFILL_NATIVE"] == "1":
                hybrid_dispatch(log, 32, args.consumer)
            else:
                (latest.neon16_dispatch if args.consumer == "neon16" else latest.dispatch)(log, 32)
        elif "tmac: compute tensor=" in log.read_text(errors="replace"):
            raise ValueError("Disabled T-MAC still executed")
    for a, b in (("off", "q8"), ("tmac", "both")):
        if (args.out / (a + "-q4.bin")).read_bytes() != (args.out / (b + "-q4.bin")).read_bytes():
            raise ValueError("Q8 switch changed the Q4 operator")
    if optimized:
        size = 4096 * 4
        native, tmac, hybrid = [(args.out / (name + "-q4.bin")).read_bytes() for name in ("off", "tmac", "tmac_hybrid")]
        if hybrid[:size] != tmac[:size] or hybrid[size:] != native[size:]:
            raise ValueError("Hybrid outputs differ from the selected original consumers")
        for a, b in (("off", "q8_gemv"), ("tmac_hybrid", "optimized")):
            if (args.out / (a + "-q4.bin")).read_bytes() != (args.out / (b + "-q4.bin")).read_bytes():
                raise ValueError("New Q8 switch changed the Q4 operator")
    model_results = []
    gate_failures = []
    for index, model in enumerate(args.model):
        checksum = latest.digest(model)
        for threads in args.threads:
            current_prefix = ["numactl", "--physcpubind=" + ",".join(map(str, profile["cpus"][:threads])), f"--membind={profile['node']}"]
            contexts = [(True, 0), (False, 0)]
            if getattr(args, "benchmark", False):
                contexts.append((True, 1024))
            for flash, history in contexts:
                outputs = {}
                observed = {}
                for name, setting in selected_modes.items():
                    tmac, dot = setting
                    prefix_name = f"model{index}-t{threads}-fa{int(flash)}" + (f"-h{history}" if history else "")
                    path = args.out / f"{prefix_name}-{name}.f32"
                    current = mode_env(dict(env, OMP_NUM_THREADS=str(threads)), name, setting)
                    print(f"Checking model {index}, t{threads}, fa{int(flash)}, history={history}, {name}", flush=True)
                    latest.run([*current_prefix, build / "test-q8-single-token-logits", model, threads, path,
                                *([] if flash else ["--no-flash-attn"]), *(["--history1024"] if history else [])], path.with_suffix(".log"), env=current)
                    text = path.with_suffix(".log").read_text(errors="replace")
                    tensors = []
                    if "tmac: compute tensor=" in text:
                        if tmac != "1":
                            raise ValueError("Disabled T-MAC executed during model validation")
                        if current["GGML_TMAC_PREFILL_NATIVE"] == "1":
                            tensors = hybrid_dispatch(path.with_suffix(".log"), consumer=args.consumer)
                        else:
                            tensors = (latest.neon16_dispatch if args.consumer == "neon16" else latest.dispatch)(path.with_suffix(".log"))
                    if dot == "0" and TRACE in text:
                        raise ValueError("Disabled Q8 dot executed during model validation")
                    if current["GGML_Q8_0_GEMV_ROWS"] == "1" and GEMV_TRACE in text:
                        raise ValueError("Disabled GEMV4 executed during model validation")
                    native_bytes = dict(re.findall(r"tmac: native_prefill tensor=(\S+) bytes=(\d+)", text))
                    observed[name] = {"tmac_tensors": tensors, "q8_dot_observed": TRACE in text,
                        "q8_gemv4_observed": GEMV_TRACE in text,
                        "native_prefill_observed": "consumer=native_prefill" in text,
                        "native_prefill_weight_bytes": sum(map(int, native_bytes.values()))}
                    outputs[name] = path
                if optimized:
                    if observed["q8"]["q8_dot_observed"] and not observed["q8_gemv"]["q8_gemv4_observed"]:
                        raise ValueError("Four-output GEMV was not observed in the Q8 model")
                    if observed["tmac"]["tmac_tensors"] and (not observed["tmac_hybrid"]["native_prefill_observed"] or observed["tmac_hybrid"]["tmac_tensors"] != observed["tmac"]["tmac_tensors"]):
                        raise ValueError("Native prefill was not observed with unchanged T-MAC tensor coverage")
                for name in selected_modes:
                    rows = logits_comparison(outputs["off"], outputs[name])
                    model_results.append({"model": str(model), "model_sha256": checksum, "threads": threads,
                        "flash_attn": flash, "history": history, "mode": name, "dispatch": observed[name], "steps": rows})
                    latest.write(args.out / "model-correctness.json", model_results)
                    if any(row["status"] != "pass" for row in rows):
                        gate_failures.append({"model": str(model), "threads": threads, "flash_attn": flash,
                            "history": history, "mode": name, "failed_steps": [row["step"] for row in rows if row["status"] != "pass"]})
                        print(f"Logits gate failed: model {index}, t{threads}, fa{int(flash)}, history={history}, {name}; continuing independent checks", flush=True)
        if latest.digest(model) != checksum:
            raise ValueError("Model changed during checks")
    manifest.update(status="operators_and_model_smoke_pass" if args.model else "operators_pass_models_pending",
        model_gate_failures=gate_failures, models_checked=len(args.model), binaries_sha256={name: latest.digest(build / name) for name in
            ("bin/llama-bench", "test-q8-single-token-logits", "tmac-combined-check")})
    if gate_failures:
        manifest["status"] = "model_logits_failed"
    latest.write(args.out / "manifest.json", manifest)
    if getattr(args, "benchmark", False):
        benchmark(args, manifest, env)
    if gate_failures:
        raise ValueError("Combined model logits gate failed; independent results are saved and failed modes were not timed")


def benchmark(args, manifest, env):
    if manifest["status"] not in ("operators_and_model_smoke_pass", "model_logits_failed"):
        raise ValueError("Model correctness must finish before benchmarks")
    correctness = json.loads((args.out / "model-correctness.json").read_text())
    configured = modes(getattr(args, "optimize", False))
    profile = manifest["profile"]
    manifest.update(benchmark_reference="corrected_kunpeng", benchmark_threads=args.threads, benchmark_cases=args.cases,
        benchmark_scope="full" if set(args.threads) == {1, 16, 32} and set(args.cases) == set(latest.CASES) else "subset",
        benchmark_model_modes={}, benchmark_excluded_modes={})
    records = []
    for model_index, model in enumerate(args.model):
        checks = [row for row in correctness if row["model"] == str(model)]
        q4 = any(row["dispatch"]["tmac_tensors"] for row in checks)
        q8 = any(row["dispatch"]["q8_dot_observed"] for row in checks)
        if q4 and not q8:
            variants = [name for name in ("off", "tmac", "tmac_hybrid") if name in configured]
        elif q8 and not q4:
            variants = [name for name in ("off", "q8", "q8_gemv") if name in configured]
        else:
            variants = list(configured)
        required = {(flash, history) for flash, history in ((True, 0), (False, 0), (True, 1024))}
        excluded = []
        for mode in variants:
            selected = [row for row in checks if row["mode"] == mode]
            for threads in args.threads:
                completed = {(row["flash_attn"], row.get("history", 0)) for row in selected if row["threads"] == threads and len(row["steps"]) == 9}
                if not required.issubset(completed):
                    raise ValueError("Complete short and long-context correctness is required before timing")
            if any(step["status"] != "pass" for row in selected for step in row["steps"]):
                excluded.append(mode)
        if "off" in excluded:
            raise ValueError("Benchmark reference failed model correctness")
        variants = [mode for mode in variants if mode not in excluded]
        manifest["benchmark_excluded_modes"][str(model)] = excluded
        manifest["benchmark_model_modes"][str(model)] = variants
        if excluded:
            print(f"Excluded from all timing for {model.name}: {', '.join(excluded)}; model logits gate failed", flush=True)
        latest.write(args.out / "manifest.json", manifest)
        expected_hashes = {row["model_sha256"] for row in checks}
        if expected_hashes != {latest.digest(model)}:
            raise ValueError("Benchmark model differs from validated model")
        for threads in args.threads:
            required = {(mode, flash, history) for mode in variants for flash, history in ((True, 0), (False, 0), (True, 1024))}
            completed = {(row["mode"], row["flash_attn"], row.get("history", 0)) for row in checks if row["threads"] == threads and len(row["steps"]) == 9 and all(step["status"] == "pass" for step in row["steps"])}
            if not required.issubset(completed):
                raise ValueError("Complete short and long-context correctness is required before timing")
            prefix = ["numactl", "--physcpubind=" + ",".join(map(str, profile["cpus"][:threads])), f"--membind={profile['node']}"]
            for case_index, (case, (pp, tg, depth)) in enumerate(latest.CASES.items()):
                if case not in args.cases:
                    continue
                offset = (model_index + case_index + threads) % len(variants)
                for mode in variants[offset:] + variants[:offset]:
                    current = mode_env(dict(env, OMP_NUM_THREADS=str(threads)), mode, configured[mode])
                    if current["GGML_Q8_0_SINGLE_TOKEN_DOT"] == "trace":
                        current["GGML_Q8_0_SINGLE_TOKEN_DOT"] = "1"
                    path = args.out / f"bench-model{model_index}-{case}-t{threads}-{mode}.json"
                    print(f"Benchmarking model {model_index}, t{threads}, {case}, {mode}", flush=True)
                    latest.run([*prefix, args.out / "build/bin/llama-bench", "-m", model, "-ngl", "0", "-t", threads,
                        "-b", profile["batch"], "-ub", profile["ubatch"], "-ctk", "f16", "-ctv", "f16", "-fa", "1", "-mmp", "1",
                        "-p", pp, "-n", tg, "-d", depth, "-r", profile["reps"], "-v", "-o", "json"],
                        path.with_suffix(".log"), env=current, output=path)
                    data = json.loads(path.read_text())
                    if len(data) != 1:
                        raise ValueError("Expected one benchmark record")
                    row = data[0]
                    if tuple(row[key] for key in ("n_prompt", "n_gen", "n_depth", "n_threads")) != (pp, tg, depth, threads):
                        raise ValueError("Benchmark case mismatch")
                    if row["n_batch"] != profile["batch"] or row["n_ubatch"] != profile["ubatch"] or row["flash_attn"] != 1 or row["type_k"] != "f16" or row["type_v"] != "f16" or row["n_gpu_layers"] != 0:
                        raise ValueError("Benchmark protocol mismatch")
                    if len(row["samples_ns"]) != profile["reps"] or not all(value > 0 for value in row["samples_ns"]):
                        raise ValueError("Invalid benchmark samples")
                    if not math.isfinite(row["avg_ts"]) or row["avg_ts"] <= 0 or not math.isfinite(row["stddev_ts"]) or row["stddev_ts"] < 0:
                        raise ValueError("Invalid benchmark throughput")
                    records.append({"model": str(model), "mode": mode, "case": case, "threads": threads,
                        "avg_tps": row["avg_ts"], "stddev_tps": row["stddev_ts"]})
                    latest.write(args.out / "benchmark-summary.json", records)
        if expected_hashes != {latest.digest(model)}:
            raise ValueError("Model changed during benchmarks")
    comparison = []
    for row in records:
        reference = next(value for value in records if value["model"] == row["model"] and value["case"] == row["case"] and value["threads"] == row["threads"] and value["mode"] == "off")
        previous_mode = {"tmac_hybrid": "tmac", "q8_gemv": "q8", "optimized": "both"}.get(row["mode"], "off")
        previous = next((value for value in records if value["model"] == row["model"] and value["case"] == row["case"] and value["threads"] == row["threads"] and value["mode"] == previous_mode), None)
        comparison.append(dict(row, over_corrected_kunpeng=float(row["avg_tps"]) / float(reference["avg_tps"]),
            previous_mode=previous_mode, over_previous_optimization=float(row["avg_tps"]) / float(previous["avg_tps"]) if previous else None))
    latest.write(args.out / "benchmark-comparison.json", comparison)
    partial = any(manifest["benchmark_excluded_modes"].values()) or bool(manifest.get("model_gate_failures"))
    manifest["benchmark_status"] = "passed_modes_only" if partial else "all_passed"
    manifest["status"] = "model_logits_failed" if partial else "operators_models_and_benchmarks_pass"
    latest.write(args.out / "manifest.json", manifest)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kunpeng-source", type=Path, required=True, help="Git repository containing the pinned Kunpeng base; current checkout is not modified")
    parser.add_argument("--run", type=Path, required=True, help="completed c622f62 T-MAC run supplying frozen generated kernels")
    parser.add_argument("--out", type=Path, required=True, help="new isolated source/build/result directory")
    parser.add_argument("--consumer", choices=("fused", "neon16"), default="neon16")
    parser.add_argument("--allow-host-change", action="store_true")
    parser.add_argument("--numa-node", type=int)
    parser.add_argument("--model", type=Path, action="append", default=[], help="optional GGUF to check in all four modes; repeat for Q4 and Q8")
    parser.add_argument("--threads", type=int, nargs="+", choices=(1, 16, 32), default=[1, 16, 32], help="model smoke thread counts")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true", help="write source and patches without building or executing ARM code")
    parser.add_argument("--optimize", action="store_true", help="also validate native Q4 prefill and four-output Q8 GEMV candidates")
    parser.add_argument("--benchmark", action="store_true", help="measure selected model cases only after all correctness gates pass")
    parser.add_argument("--cases", nargs="+", choices=tuple(latest.CASES), default=list(latest.CASES))
    args = parser.parse_args()
    for name in ("kunpeng_source", "run", "out"):
        setattr(args, name, getattr(args, name).resolve())
    args.model = [path.resolve() for path in args.model]
    if args.out.exists() or args.jobs < 1:
        parser.error("--out must be new and --jobs must be positive")
    if args.benchmark and (not args.model or args.prepare_only):
        parser.error("--benchmark requires --model and a full build/check")
    if len(set(args.threads)) != len(args.threads) or len(set(args.cases)) != len(args.cases):
        parser.error("Thread counts and cases must be distinct")
    try:
        frozen = json.loads((args.run / "manifest.json").read_text())
        if frozen.get("commit") != latest.PIN or frozen.get("status") != "smoke_and_benchmark_pass":
            raise ValueError("Choose a successful pinned official T-MAC run")
        if not args.prepare_only and (platform.system() != "Linux" or platform.machine() != "aarch64"):
            raise ValueError("Full build/check requires the Linux AArch64 server; use --prepare-only locally")
        manifest = prepare(args, frozen)
        if not args.prepare_only:
            build_and_check(args, frozen, manifest)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as error:
        print(f"Failed: {error}", file=sys.stderr)
        if args.out.exists():
            (args.out / "failure.log").write_text(traceback.format_exc())
            path = args.out / "manifest.json"
            result = json.loads(path.read_text()) if path.exists() else {}
            result.update(status="failed", error=str(error))
            latest.write(path, result)
        return 1
    finally:
        if args.out.exists():
            with tarfile.open(args.out / "combined-logs.tar.gz", "w:gz") as archive:
                logits_hashes = {}
                for path in args.out.iterdir():
                    if path.suffix in (".json", ".jsonl", ".log", ".patch", ".f32", ".bin"):
                        if path.suffix == ".f32":
                            checksum = latest.digest(path)
                            if checksum in logits_hashes:
                                info = archive.gettarinfo(str(path), arcname=path.name)
                                info.type, info.size, info.linkname = tarfile.LNKTYPE, 0, logits_hashes[checksum]
                                archive.addfile(info)
                                continue
                            logits_hashes[checksum] = path.name
                        archive.add(path, arcname=path.name)
                for name in ("CMakeCache.txt", "compile_commands.json"):
                    path = args.out / "build" / name
                    if path.exists():
                        archive.add(path, arcname="build/" + name)
                archive.add(Q8_PATCH, arcname=Q8_PATCH.name)
            print(f"Return archive: {args.out / 'combined-logs.tar.gz'}")
    print(f"Prepared combined engine: {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
