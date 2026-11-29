import argparse
import array
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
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
        for broken in (None, "q8", "q4", "logits"):
            with self.subTest(broken=broken), tempfile.TemporaryDirectory() as directory:
                out = Path(directory)
                model = out / "model.gguf"
                model.write_bytes(b"fixture")
                args = argparse.Namespace(out=out, allow_host_change=True, numa_node=2, jobs=4,
                    consumer="neon16", model=[model], threads=[32])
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
                    elif output is not None and output.name == "fused-check.json":
                        output.write_text('{"status":"pass","cases":50,"bitwise_equal":true}')
                    elif output is not None:
                        assert env is not None
                        paired = env["GGML_TMAC"] == "1"
                        name = "paired" if paired else "native"
                        if broken == "q4" and env["GGML_Q8_0_SINGLE_TOKEN_DOT"] == "trace":
                            name += "bad"
                        Path(values[-1]).write_bytes(name.encode())
                        output.write_text('{"status":"pass"}\n')
                        if paired:
                            log.write_text("tmac: packed tensor=w layout=sve256_pair_k_v1\ntmac: compute tensor=w threads=32 kernel_N=1 consumer=fused neon_outputs=16\n")
                    else:
                        path = Path(values[-2] if values[-1] == "--no-flash-attn" else values[-1])
                        data = array.array("f", [1] * 18)
                        if broken == "logits" and "both" in path.name:
                            data[-1] = 2
                        path.write_bytes(data.tobytes())

                manifest = {}
                with mock.patch.object(combined.latest, "execution_profile", return_value=profile), \
                        mock.patch.object(combined.subprocess, "check_output", return_value="compiler\n"), \
                        mock.patch.object(combined.latest, "run", side_effect=fake_run), mock.patch("builtins.print"):
                    if broken:
                        with self.assertRaises(ValueError):
                            combined.build_and_check(args, {"profile": profile}, manifest)
                        self.assertNotIn("models_checked", manifest)
                    else:
                        combined.build_and_check(args, {"profile": profile}, manifest)
                        self.assertEqual(checks, ["attention", *combined.MODES.values()])
                        self.assertEqual(manifest["status"], "operators_and_model_smoke_pass")
                        results = json.loads((out / "model-correctness.json").read_text())
                        self.assertEqual(len(results), 8)
                        self.assertEqual({row["flash_attn"] for row in results}, {False, True})
                        self.assertTrue(all(len(row["steps"]) == 9 for row in results))


if __name__ == "__main__":
    unittest.main()
