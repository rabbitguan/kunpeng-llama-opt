import argparse
import array
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import tarfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
SPEC = importlib.util.spec_from_file_location("tmac_combined", ROOT / "tools/kunpeng_tmac_q8.py")
assert SPEC is not None and SPEC.loader is not None
combined = importlib.util.module_from_spec(SPEC)
with mock.patch.object(sys, "path", [str(ROOT / "tools"), *sys.path]):
    SPEC.loader.exec_module(combined)


class CombinedTest(unittest.TestCase):
    def test_backend_uses_kunpeng_traits_and_independent_runtime_guard(self):
        for consumer in ("fused", "neon16"):
            source = combined.backend_source(consumer)
            self.assertIn('#include "ggml-cpu-traits.h"', source)
            self.assertNotIn('#include "traits.h"', source)
            self.assertIn('std::getenv("GGML_TMAC")', source)
            self.assertNotIn('getenv("GGML_Q8_0_SINGLE_TOKEN_DOT")', source)
            self.assertIn("t->type != GGML_TYPE_Q4_0", source)
            self.assertEqual("ggml_tmac::pack_sve256(" in source, consumer == "neon16")
        with self.assertRaises(ValueError):
            combined.backend_source("unknown")
        with self.assertRaises(ValueError):
            combined.replace_once("duplicate duplicate", "duplicate", "x")

    def test_logits_are_checked_per_step_and_reject_invalid_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            a, b = Path(directory) / "a.f32", Path(directory) / "b.f32"
            a.write_bytes(array.array("f", [1] * 18).tobytes())
            b.write_bytes(a.read_bytes())
            self.assertTrue(all(row["status"] == "pass" for row in combined.logits_comparison(a, b)))
            values = array.array("f", [1] * 18)
            values[-1] = 2
            b.write_bytes(values.tobytes())
            rows = combined.logits_comparison(a, b)
            self.assertEqual([row["step"] for row in rows if row["status"] == "failed"], [8])
            for data in (b"", array.array("f", [1] * 8).tobytes(), array.array("f", [float("nan")] * 18).tobytes()):
                b.write_bytes(data)
                with self.assertRaises(ValueError):
                    combined.logits_comparison(a, b)

    def test_all_switch_modes_keep_fixes_and_fail_on_cross_effects(self):
        cases = [(False, value) for value in (None, "q8", "q4", "logits")]
        cases += [(True, value) for value in (None, "gemv", "hybrid", "hybrid_dispatch", "model_hybrid", "logits")]
        for optimize, broken in cases:
            with self.subTest(optimize=optimize, broken=broken), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                model = out / "model.gguf"
                model.write_bytes(b"fixture")
                args = argparse.Namespace(out=out, allow_host_change=True, numa_node=2, jobs=4,
                    consumer="neon16", model=[model], threads=[32], optimize=optimize, benchmark=optimize)
                if broken == "logits":
                    other = out / "other.gguf"
                    other.write_bytes(b"other model")
                    args.model.append(other)
                profile = {"cpus": list(range(128, 192, 2)), "node": 2, "arm_arch": "armv8.6-a+sve+dotprod+i8mm+fp16",
                    "toolchain": {"env": {}, "CMAKE_C_COMPILER": "gcc", "CMAKE_CXX_COMPILER": "g++",
                        "CMAKE_C_COMPILER_version": "compiler", "CMAKE_CXX_COMPILER_version": "compiler"}}
                checks = []

                def fake_run(command, log, *, env=None, output=None):
                    values = list(map(str, command))
                    log.write_text("log\n")
                    if values[0] == "cmake":
                        build = out / "build"
                        (build / "bin").mkdir(parents=True, exist_ok=True)
                        (build / "CMakeCache.txt").write_text("TMAC_HAS_FLOAT16:INTERNAL=0\n")
                        for name in ("bin/llama-bench", "test-q8-single-token-logits", "tmac-combined-check"):
                            (build / name).write_bytes(b"binary")
                    elif values[-1] == "--f16-attention-range":
                        checks.append("attention")
                    elif values[-1] == "--q8-single-token":
                        assert env is not None
                        checks.append((env["GGML_TMAC"], env["GGML_Q8_0_SINGLE_TOKEN_DOT"]))
                        if env["GGML_Q8_0_SINGLE_TOKEN_DOT"] == "trace" and broken != "q8":
                            log.write_text(combined.TRACE)
                            if env["GGML_Q8_0_GEMV_ROWS"] == "4" and broken != "gemv":
                                with log.open("a") as stream:
                                    stream.write("\n" + combined.GEMV_TRACE)
                    elif output is not None and output.name == "fused-check.json":
                        output.write_text('{"status":"pass","cases":50,"bitwise_equal":true}')
                    elif output is not None and output.name == "q8-gemv-check.json":
                        output.write_text('{"status":"pass","cases":50,"outputs":4}')
                    elif output is not None:
                        assert env is not None
                        paired = env["GGML_TMAC"] == "1"
                        native, fused = b"n" * (4096 * 40 * 4), b"t" * (4096 * 40 * 4)
                        data = fused if paired else native
                        hybrid = env["GGML_TMAC_PREFILL_NATIVE"] == "1"
                        if paired and hybrid:
                            data = fused[:4096 * 4] + native[4096 * 4:]
                            if broken == "hybrid":
                                data = native
                        if broken == "q4" and env["GGML_Q8_0_SINGLE_TOKEN_DOT"] == "trace":
                            data += b"bad"
                        Path(values[-1]).write_bytes(data)
                        output.write_text('{"status":"pass"}\n')
                        if paired:
                            text = "tmac: packed tensor=w layout=sve256_pair_k_v1\ntmac: compute tensor=w rows=1 threads=32 kernel_N=1 consumer=fused neon_outputs=16\n"
                            if hybrid:
                                kind = "fused" if broken == "hybrid_dispatch" else "native_prefill"
                                text += f"tmac: compute tensor=w rows=7 threads=32 kernel_N=0 consumer={kind} buffer=CPU_AARCH64\n"
                            log.write_text(text)
                    else:
                        index = next(i for i, value in enumerate(values) if value.endswith("/test-q8-single-token-logits"))
                        path = Path(values[index + 3])
                        data = array.array("f", [1] * 18)
                        if broken == "logits" and "both" in path.name:
                            data[-1] = 2
                        path.write_bytes(data.tobytes())
                        assert env is not None
                        if env["GGML_TMAC"] == "1":
                            text = "tmac: packed tensor=w layout=sve256_pair_k_v1\ntmac: compute tensor=w rows=1 threads=32 kernel_N=1 consumer=fused neon_outputs=16\n"
                            if env["GGML_TMAC_PREFILL_NATIVE"] == "1" and broken != "model_hybrid":
                                text += "tmac: compute tensor=w rows=32 threads=32 kernel_N=0 consumer=native_prefill buffer=CPU_AARCH64\ntmac: native_prefill tensor=w bytes=4096\n"
                            log.write_text(text)

                manifest = {}
                with mock.patch.object(combined.latest, "execution_profile", return_value=profile), \
                        mock.patch.object(combined.subprocess, "check_output", return_value="compiler\n"), \
                        mock.patch.object(combined.latest, "run", side_effect=fake_run), \
                        mock.patch.object(combined, "benchmark") as bench, mock.patch("builtins.print"):
                    if broken:
                        with self.assertRaises(ValueError):
                            combined.build_and_check(args, {"profile": profile}, manifest)
                        if broken == "logits":
                            self.assertEqual(manifest["models_checked"], 2)
                            self.assertEqual(manifest["status"], "model_logits_failed")
                            results = json.loads((out / "model-correctness.json").read_text())
                            self.assertEqual(len(results), 2 * (3 if optimize else 2) * len(combined.modes(optimize)))
                            self.assertEqual({row["model"] for row in results}, set(map(str, args.model)))
                            self.assertEqual({row["mode"] for row in manifest["model_gate_failures"]}, {"both"})
                            self.assertEqual(bench.call_count, int(optimize))
                        else:
                            self.assertNotIn("models_checked", manifest)
                            bench.assert_not_called()
                    else:
                        combined.build_and_check(args, {"profile": profile}, manifest)
                        self.assertEqual(checks, ["attention", *combined.modes(optimize).values()])
                        self.assertEqual(manifest["status"], "operators_and_model_smoke_pass")
                        results = json.loads((out / "model-correctness.json").read_text())
                        self.assertEqual(len(results), (3 if optimize else 2) * len(combined.modes(optimize)))
                        self.assertEqual({row["flash_attn"] for row in results}, {False, True})
                        self.assertTrue(all(len(row["steps"]) == 9 for row in results))
                        if optimize:
                            self.assertEqual({row["history"] for row in results}, {0, 1024})
                            bench.assert_called_once()

    def test_benchmarks_use_passed_models_relevant_modes_and_saved_protocol(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory)
            models = [out / "q4.gguf", out / "q8.gguf"]
            checks = []
            for i, model in enumerate(models):
                model.write_bytes(bytes([i]))
                for mode in (("off", "tmac", "tmac_hybrid") if i == 0 else ("off", "q8", "q8_gemv")):
                    for flash, history in ((True, 0), (False, 0), (True, 1024)):
                        checks.append({"model": str(model), "model_sha256": combined.latest.digest(model), "mode": mode,
                            "threads": 32, "flash_attn": flash, "history": history, "steps": [{"status": "pass"}] * 9,
                            "dispatch": {"tmac_tensors": ["w"] if i == 0 and mode != "off" else [], "q8_dot_observed": i == 1 and mode != "off"}})
            combined.latest.write(out / "model-correctness.json", checks)
            args = argparse.Namespace(out=out, model=models, optimize=True, threads=[32], cases=["pp512", "tg128"])
            profile = {"cpus": list(range(32)), "node": 2, "batch": 512, "ubatch": 512, "reps": 3}
            manifest = {"status": "operators_and_model_smoke_pass", "profile": profile}
            modes = set()

            def fake_run(command, log, *, env=None, output=None):
                assert env is not None and output is not None
                values = list(map(str, command))
                self.assertNotEqual(env["GGML_Q8_0_SINGLE_TOKEN_DOT"], "trace")
                mode = output.stem.rsplit("-", 1)[1]
                modes.add(mode)
                row = {"n_prompt": int(values[values.index("-p") + 1]), "n_gen": int(values[values.index("-n") + 1]),
                    "n_depth": int(values[values.index("-d") + 1]), "n_threads": 32, "n_batch": 512, "n_ubatch": 512,
                    "n_gpu_layers": 0, "flash_attn": 1, "type_k": "f16", "type_v": "f16", "samples_ns": [100] * 3,
                    "avg_ts": {"off": 10, "tmac": 8, "tmac_hybrid": 12, "q8": 20, "q8_gemv": 22}[mode], "stddev_ts": 0}
                output.write_text(json.dumps([row]))
                log.write_text("benchmark")

            with mock.patch.object(combined.latest, "run", side_effect=fake_run):
                combined.benchmark(args, manifest, {})
                self.assertEqual(manifest["status"], "operators_models_and_benchmarks_pass")
                self.assertEqual(modes, {"off", "tmac", "tmac_hybrid", "q8", "q8_gemv"})
                result = json.loads((out / "benchmark-comparison.json").read_text())
                self.assertEqual(len(result), 12)
                self.assertTrue(all(row["over_corrected_kunpeng"] == row["avg_tps"] / 10 for row in result))
                self.assertTrue(all(row["over_previous_optimization"] == 1.1 for row in result if row["mode"] == "q8_gemv"))
                self.assertTrue(all(row["over_previous_optimization"] == 1.5 for row in result if row["mode"] == "tmac_hybrid"))
                manifest["status"] = "failed"
                with self.assertRaises(ValueError):
                    combined.benchmark(args, manifest, {})
                manifest["status"] = "operators_and_model_smoke_pass"
                combined.latest.write(out / "model-correctness.json", [row for row in checks if not row["history"]])
                with self.assertRaisesRegex(ValueError, "long-context"):
                    combined.benchmark(args, manifest, {})

                checks = json.loads(json.dumps(checks))
                failed = next(row for row in checks if row["model"] == str(models[0]) and row["mode"] == "tmac" and row["history"] == 1024)
                failed["steps"][0]["status"] = "failed"
                combined.latest.write(out / "model-correctness.json", checks)
                manifest["status"] = "model_logits_failed"
                modes.clear()
                combined.benchmark(args, manifest, {})
                self.assertEqual(manifest["status"], "model_logits_failed")
                self.assertEqual(manifest["benchmark_status"], "passed_modes_only")
                self.assertEqual(manifest["benchmark_excluded_modes"], {str(models[0]): ["tmac"], str(models[1]): []})
                self.assertEqual(modes, {"off", "tmac_hybrid", "q8", "q8_gemv"})
                result = json.loads((out / "benchmark-comparison.json").read_text())
                self.assertEqual(len(result), 10)
                self.assertTrue(all(row["over_previous_optimization"] is None for row in result if row["mode"] == "tmac_hybrid"))
                self.assertTrue(all(row["over_previous_optimization"] == 1.1 for row in result if row["mode"] == "q8_gemv"))
                failed = next(row for row in checks if row["model"] == str(models[0]) and row["mode"] == "off")
                failed["steps"][0]["status"] = "failed"
                combined.latest.write(out / "model-correctness.json", checks)
                modes.clear()
                with self.assertRaisesRegex(ValueError, "reference failed"):
                    combined.benchmark(args, manifest, {})
                self.assertFalse(modes)

    def test_failure_archive_keeps_deduplicated_logits_readable(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            run = root / "run"
            run.mkdir()
            (run / "manifest.json").write_text(json.dumps({"commit": combined.latest.PIN, "status": "smoke_and_benchmark_pass"}))
            out = root / "out"

            def fail_prepare(args, frozen):
                out.mkdir()
                (out / "a.f32").write_bytes(b"same logits")
                (out / "b.f32").write_bytes(b"same logits")
                raise ValueError("fixture failure")

            argv = ["test", "--prepare-only", "--kunpeng-source", str(root), "--run", str(run), "--out", str(out)]
            with mock.patch.object(sys, "argv", argv), mock.patch.object(combined, "prepare", side_effect=fail_prepare), mock.patch("builtins.print"):
                self.assertEqual(combined.main(), 1)
            with tarfile.open(out / "combined-logs.tar.gz") as archive:
                a, b = archive.extractfile("a.f32"), archive.extractfile("b.f32")
                assert a is not None and b is not None
                self.assertEqual(a.read(), b.read())
                self.assertTrue(archive.getmember("a.f32").islnk() or archive.getmember("b.f32").islnk())
                self.assertIn("failure.log", archive.getnames())


if __name__ == "__main__":
    unittest.main()
