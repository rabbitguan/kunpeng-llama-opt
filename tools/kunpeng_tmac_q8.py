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
    return replace_once(source, "ggml_backend_buffer_type_t ggml_backend_cpu_tmac_buffer_type() {\n",
                        "ggml_backend_buffer_type_t ggml_backend_cpu_tmac_buffer_type() {\n"
                        '    const char * enabled = std::getenv("GGML_TMAC");\n'
                        '    if (!enabled || std::strcmp(enabled, "1")) return nullptr;\n')


def integrate(tree, consumer):
    paths = ["ggml/CMakeLists.txt", "ggml/src/ggml-cpu/CMakeLists.txt", "ggml/src/ggml-cpu/ggml-cpu.cpp"]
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
    folder = tree / "ggml/src/ggml-cpu/tmac"
    folder.mkdir()
    (folder / "tmac.cpp").write_text(backend_source(consumer))
    for name in ("tmac.h", "fused.h"):
        shutil.copy2(ROOT / "ggml/src/ggml-cpu/tmac" / name, folder / name)
    check = (ROOT / "tmac_experiment/latest/check.cpp").read_text()
    (tree / "tmac-combined-check.cpp").write_text(replace_once(check, '"CPU_REPACK"', '"CPU_AARCH64"'))
    names = paths + ["ggml/src/ggml-cpu/tmac/" + name for name in ("tmac.cpp", "tmac.h", "fused.h")] + ["tmac-combined-check.cpp"]
    return "".join("".join(difflib.unified_diff(original.get(name, "").splitlines(keepends=True),
        (tree / name).read_text().splitlines(keepends=True), fromfile="a/" + name if name in original else "/dev/null", tofile="b/" + name)) for name in names)


def prepare(args, frozen):
    out = args.out
    out.mkdir(parents=True)
    manifest = {"status": "preparing", "base_commit": BASE, "q8_source_commit": Q8_COMMIT,
        "tmac_branch_commit": subprocess.check_output(["git", "-C", ROOT, "rev-parse", "HEAD"], text=True).strip(),
        "q8_patch_sha256": latest.digest(Q8_PATCH), "tmac_consumer": args.consumer,
        "switches": {"GGML_TMAC": "Q4_0 only, 0/1", "GGML_Q8_0_SINGLE_TOKEN_DOT": "Q8_0 single column only, 0/1/trace"},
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
    (out / "combined.patch").write_bytes(Q8_PATCH.read_bytes() + integration.encode())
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
        fused_header_sha256=latest.digest(tree / "ggml/src/ggml-cpu/tmac/fused.h"))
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
    profile = latest.execution_profile(frozen["profile"], args.allow_host_change, args.numa_node)
    manifest.update(profile=profile, baseline_profile=frozen["profile"])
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
                "test-sdpa-f16q80-opt", "test-q8-single-token-logits", "--parallel", args.jobs], args.out / "build.log", env=env)
    manifest["compiled_half_storage"] = latest.compiled_half_storage(build / "CMakeCache.txt")
    prefix = ["numactl", "--physcpubind=" + ",".join(map(str, profile["cpus"])), f"--membind={profile['node']}"]
    latest.run([*prefix, build / "tmac-fused-check"], args.out / "fused-check.log", env=env, output=args.out / "fused-check.json")
    if json.loads((args.out / "fused-check.json").read_text()) != {"status": "pass", "cases": 50, "bitwise_equal": True}:
        raise ValueError("Fused kernel gate failed")
    latest.run([*prefix, build / "test-sdpa-f16q80-opt", "--f16-attention-range"], args.out / "attention-range.log", env=env)
    for name, (tmac, dot) in MODES.items():
        current = dict(env, GGML_TMAC=tmac, GGML_Q8_0_SINGLE_TOKEN_DOT=dot)
        print(f"Checking switches: {name}", flush=True)
        q8_log = args.out / (name + "-q8.log")
        latest.run([*prefix, build / "test-sdpa-f16q80-opt", "--q8-single-token"], q8_log, env=current)
        if (TRACE in q8_log.read_text(errors="replace")) != (dot == "trace"):
            raise ValueError(f"Q8 dispatch mismatch: {name}")
        output = args.out / (name + "-q4.bin")
        log = args.out / (name + "-q4.log")
        latest.run([*prefix, build / "tmac-combined-check", "--bench-tmac" if tmac == "1" else "--bench-native", "32", output],
                   log, env=current, output=args.out / (name + "-q4.jsonl"))
        if tmac == "1":
            (latest.neon16_dispatch if args.consumer == "neon16" else latest.dispatch)(log, 32)
        elif "tmac: compute tensor=" in log.read_text(errors="replace"):
            raise ValueError("Disabled T-MAC still executed")
    for a, b in (("off", "q8"), ("tmac", "both")):
        if (args.out / (a + "-q4.bin")).read_bytes() != (args.out / (b + "-q4.bin")).read_bytes():
            raise ValueError("Q8 switch changed the Q4 operator")
    model_results = []
    for index, model in enumerate(args.model):
        checksum = latest.digest(model)
        for threads in args.threads:
            current_prefix = ["numactl", "--physcpubind=" + ",".join(map(str, profile["cpus"][:threads])), f"--membind={profile['node']}"]
            for flash in (True, False):
                outputs = {}
                observed = {}
                for name, (tmac, dot) in MODES.items():
                    path = args.out / f"model{index}-t{threads}-fa{int(flash)}-{name}.f32"
                    current = dict(env, OMP_NUM_THREADS=str(threads), GGML_TMAC=tmac, GGML_Q8_0_SINGLE_TOKEN_DOT=dot)
                    print(f"Checking model {index}, t{threads}, fa{int(flash)}, {name}", flush=True)
                    latest.run([*current_prefix, build / "test-q8-single-token-logits", model, threads, path,
                                *([] if flash else ["--no-flash-attn"])], path.with_suffix(".log"), env=current)
                    text = path.with_suffix(".log").read_text(errors="replace")
                    tensors = []
                    if "tmac: compute tensor=" in text:
                        if tmac != "1":
                            raise ValueError("Disabled T-MAC executed during model validation")
                        tensors = (latest.neon16_dispatch if args.consumer == "neon16" else latest.dispatch)(path.with_suffix(".log"))
                    if dot == "0" and TRACE in text:
                        raise ValueError("Disabled Q8 dot executed during model validation")
                    observed[name] = {"tmac_tensors": tensors, "q8_dot_observed": TRACE in text}
                    outputs[name] = path
                for name in MODES:
                    rows = logits_comparison(outputs["off"], outputs[name])
                    model_results.append({"model": str(model), "model_sha256": checksum, "threads": threads,
                        "flash_attn": flash, "mode": name, "dispatch": observed[name], "steps": rows})
                    latest.write(args.out / "model-correctness.json", model_results)
                    if any(row["status"] != "pass" for row in rows):
                        raise ValueError("Combined model logits gate failed")
        if latest.digest(model) != checksum:
            raise ValueError("Model changed during checks")
    manifest.update(status="operators_and_model_smoke_pass" if args.model else "operators_pass_models_pending",
        models_checked=len(args.model), binaries_sha256={name: latest.digest(build / name) for name in
            ("bin/llama-bench", "test-q8-single-token-logits", "tmac-combined-check")})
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
    args = parser.parse_args()
    for name in ("kunpeng_source", "run", "out"):
        setattr(args, name, getattr(args, name).resolve())
    args.model = [path.resolve() for path in args.model]
    if args.out.exists() or args.jobs < 1:
        parser.error("--out must be new and --jobs must be positive")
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
                for path in args.out.iterdir():
                    if path.suffix in (".json", ".jsonl", ".log", ".patch", ".f32", ".bin"):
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
