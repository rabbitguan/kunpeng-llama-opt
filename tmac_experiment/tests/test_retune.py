import argparse
import array
import json
import os
from pathlib import Path
import struct
import subprocess
import tarfile
import io
import sys
import tempfile
import unittest
import venv
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'tools'))
import kunpeng_tmac_retune as retune
import kunpeng_tmac_environment as environment


class RetuneTest(unittest.TestCase):
    def test_source_patch_is_applied_to_snapshot_inside_git_checkout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            subprocess.run(['git', 'init', '--quiet', root], check=True)
            tree = root / 'results' / 'snapshot'
            tree.mkdir(parents=True)
            source = tree / 'selector.cpp'
            source.write_text('auto selector = 8;\n')
            patch = root / 'selector.patch'
            patch.write_text(
                '--- a/selector.cpp\n'
                '+++ b/selector.cpp\n'
                '@@ -1 +1 @@\n'
                '-auto selector = 8;\n'
                '+auto selector = 4;\n'
            )
            retune.apply_source_patch(tree, patch, root / 'patch.log', os.environ)
            self.assertEqual(source.read_text(), 'auto selector = 4;\n')

    def test_cli_preserves_virtual_environment_python_and_its_prefix(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            virtual = root / 'venv'
            venv.EnvBuilder(with_pip=False, symlinks=True).create(virtual)
            python = virtual / 'bin/python'
            self.assertTrue(python.is_symlink())
            def execute(args):
                self.assertEqual(args.python, python.absolute())
                prefix = retune.version([args.python, '-c', 'import sys; print(sys.prefix)'])
                self.assertEqual(Path(prefix).resolve(), virtual.resolve())
                args.out.mkdir()
                retune.write(args.out / 'manifest.json', {'status': 'smoke_pass'})
            argv = ['retune.py', 'smoke', '--python', str(python), '--out', str(root / 'output')]
            with mock.patch.object(sys, 'argv', argv), mock.patch.object(retune, 'execute', side_effect=execute):
                self.assertEqual(retune.main(), 0)

    def test_optional_tvm_gitlink_dirt_is_allowed_but_core_and_required_changes_fail(self):
        pin = '4e8810b1a8637695171ed346ce68f6984e585ef4'
        def record(old_mode, new_mode, path, old_sha=pin):
            return f':{old_mode} {new_mode} {old_sha} {"0" * 40} M\0{path}\0'.encode()
        optional = record('160000', '160000', '3rdparty/cnpy')
        with mock.patch.object(retune.subprocess, 'check_output', return_value=optional):
            retune.validate_tvm_worktree(Path('/fixture/tvm'), {'3rdparty/cnpy': pin})
        for change in (record('100644', '100644', 'src/target/llvm/codegen_llvm.cc'),
                       record('160000', '160000', '3rdparty/dlpack'),
                       record('160000', '100644', '3rdparty/cnpy'),
                       record('160000', '160000', '3rdparty/cnpy', '1' * 40)):
            with mock.patch.object(retune.subprocess, 'check_output', return_value=optional + change):
                with self.assertRaisesRegex(ValueError, 'Keep TVM source changes'):
                    retune.validate_tvm_worktree(Path('/fixture/tvm'), {'3rdparty/cnpy': pin})

    def test_existing_runner_exposes_retuning_without_loading_TVM(self):
        result = subprocess.run([sys.executable, str(ROOT / 'tools/kunpeng_tmac_latest.py'), 'retune', '--help'],
                                capture_output=True, text=True, timeout=30)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('{smoke,small,full}', result.stdout)

    def test_stepwise_gate_rejects_nan_dimensions_and_absolute_error(self):
        with tempfile.TemporaryDirectory() as directory:
            ref, got = (Path(directory) / name for name in ('ref.bin', 'got.bin'))
            values = array.array('f', [100.0] * (2 * len(retune.STAGES)))
            header = struct.pack('=II', 0x544d4c47, len(values))
            ref.write_bytes(header + values.tobytes())
            values[-1] += 1.1
            got.write_bytes(header + values.tobytes())
            rows = retune.compare_validation(ref, got, 2)
            self.assertLess(rows[-1]['nmse'], .001)
            self.assertEqual(rows[-1]['status'], 'failed')
            self.assertFalse(rows[-1]['top1_equal'])
            values[-1] = float('nan')
            got.write_bytes(header + values.tobytes())
            with self.assertRaisesRegex(ValueError, 'Nonfinite'):
                retune.compare_validation(ref, got, 2)
            with self.assertRaisesRegex(ValueError, 'dimensions'):
                retune.compare_validation(ref, got, 3)

    def test_selection_uses_all_three_stream_rounds_not_fastest_hot_sample(self):
        rows = []
        for bm, stream in ((256, (100, 102, 1)), (128, (90, 91, 92))):
            for value in stream:
                rows.append({'shape': 'kv', 'bm': bm, 'rows': 1, 'weight_mode': 'stream', 'median_graph_us': value})
                rows.append({'shape': 'kv', 'bm': bm, 'rows': 1, 'weight_mode': 'hot', 'median_graph_us': 1 if bm == 256 else 99})
        selected, ranking = retune.select_schedules(rows, ['kv'])
        self.assertEqual(selected['kv'], 128)
        self.assertEqual(ranking['kv'][1]['median_of_three_stream_us'], 100)
        with self.assertRaises(ValueError):
            retune.select_schedules(rows[:1], ['kv'])

    def test_artifact_validation_rejects_mismatched_N_packing(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / 'kernels.h').write_text('int kernel_n1_b4(); int kernel_n8_b4();')
            (root / 'kernels.cc').write_text('int kernel() { return 0; }')
            cfg = retune.configparser.ConfigParser()
            for k, m in retune.SHAPES.values():
                for n in (1, 8):
                    cfg[f'qgemm_lut_t1_int8_m{m * 4}_k{k}_n{n}_b4'] = {
                        'bm': '256', 'simd_n_in': '16', 'simd_n_out': '8', 'kfactor': '8', 'group_size': '32',
                        'lut_scales_size': str(n * k // 32), 'scales_size': str(k * m // 32), 'n_tile_num': str(m // 64)}
            with (root / 'kcfg.ini').open('w') as stream:
                cfg.write(stream)
            retune.check_generated(root, [1, 8])
            cfg['qgemm_lut_t1_int8_m4096_k4096_n8_b4']['bm'] = '128'
            cfg['qgemm_lut_t1_int8_m4096_k4096_n8_b4']['n_tile_num'] = '32'
            with (root / 'kcfg.ini').open('w') as stream:
                cfg.write(stream)
            with self.assertRaisesRegex(ValueError, 'packing layout'):
                retune.check_generated(root, [1, 8])

    def test_resume_verifies_outputs_and_does_not_rerun_successful_task(self):
        with tempfile.TemporaryDirectory() as directory:
            out = Path(directory) / 'result'
            args = argparse.Namespace(out=out, resume=False)
            session = retune.Session(args, {'target': 'test'})
            product = out / 'value.txt'
            def produce(*args, **kwargs):
                product.write_text('valid')
                args[1].write_text('build log')
            with mock.patch.object(retune.latest, 'run', side_effect=produce) as run:
                session.task('stage', ['tool'], {}, [product])
                args.resume = True
                session = retune.Session(args, {'target': 'test'})
                session.task('stage', ['tool'], {}, [product])
                self.assertEqual(run.call_count, 1)
                product.write_text('modified')
                with self.assertRaisesRegex(ValueError, 'refusing to overwrite'):
                    session.task('stage', ['tool'], {}, [product])
                with self.assertRaisesRegex(ValueError, 'identical inputs'):
                    retune.Session(args, {'target': 'other'})

    def test_setup_applies_only_TMAC_patches(self):
        config = json.loads((ROOT / 'tmac_experiment/config.json').read_text())
        self.assertEqual(len(environment.repositories(config)), 6)
        with mock.patch.object(retune.experiment.subprocess, 'run') as probe:
            probe.return_value.returncode = 1
            recorder = mock.Mock()
            retune.experiment.apply_patch(recorder, ROOT)
            commands = recorder.run.call_args_list
            self.assertEqual(len(commands), 4)
            self.assertFalse(any('0003-' in str(call) for call in commands))

    def test_trace_guard_and_exact_block_tail_counts(self):
        source = (ROOT / 'ggml/src/ggml-cpu/tmac/tmac.cpp').read_text()
        self.assertIn('qgemm_lut_int8(c.bm, k, count, 4', source)
        for rows in (1, 7, 8, 9, 15, 16, 31, 32, 512):
            full, tail = divmod(rows, 8)
            addressed = []
            for block in range(full + tail):
                count = 8 if block < full else 1
                first = block * 8 if block < full else full * 8 + block - full
                addressed += list(range(first, first + count))
            self.assertEqual(addressed, list(range(rows)))

    def test_offline_restore_rebuilds_shallow_Git_objects_and_rejects_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            repo, shallow = root / 'repo', root / 'shallow'
            def git(*args):
                return subprocess.check_output(['git', *map(str, args)], stderr=subprocess.DEVNULL).decode().strip()
            git('init', repo)
            (repo / 'README').write_text('first')
            git('-C', repo, 'add', 'README')
            git('-C', repo, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-m', 'fixture')
            (repo / 'README').write_text('second')
            git('-C', repo, 'add', 'README')
            git('-C', repo, '-c', 'user.name=Fixture', '-c', 'user.email=fixture@example.invalid', 'commit', '-m', 'fixture')
            pin = git('-C', repo, 'rev-parse', 'HEAD')
            git('init', shallow)
            git('-C', shallow, 'fetch', '--depth=1', 'file://' + str(repo), pin + ':refs/heads/pinned')
            bundle = root / 'source.bundle'
            git('-C', shallow, 'bundle', 'create', bundle, 'refs/heads/pinned')
            config = json.loads((ROOT / 'tmac_experiment/config.json').read_text())
            config['source']['commit'] = pin
            for mapping in (config['source']['required_submodules'], config['source']['tvm_submodules']['required']):
                mapping.update({key: pin for key in mapping})
            rows = [{'path': path, 'commit': commit, 'url': url, 'bundle': 'source.bundle',
                     'sha256': retune.latest.digest(bundle), 'shallow': (shallow / '.git/shallow').read_text()}
                    for path, commit, url in environment.repositories(config)]
            manifest = {'source': config['source'], 'repositories': rows, 'wheels': {}, 'llvm': None,
                        'python_version': str(sys.version_info.major) + str(sys.version_info.minor)}
            archive = root / 'dependencies.tar.gz'
            with tarfile.open(archive, 'w:gz') as package:
                data = json.dumps(manifest).encode()
                info = tarfile.TarInfo('dependencies.json')
                info.size = len(data)
                package.addfile(info, io.BytesIO(data))
                package.add(bundle, arcname=bundle.name)
            with mock.patch.dict(environment.os.environ):
                environment.restore_bundle(archive, root / 'restored', config)
            self.assertEqual(git('-C', root / 'restored/source', 'rev-parse', 'HEAD'), pin)
            self.assertEqual((root / 'restored/source/README').read_text(), 'second')
            with tarfile.open(archive, 'w:gz') as package:
                package.addfile(tarfile.TarInfo('../escape'))
            with self.assertRaisesRegex(ValueError, 'Unsafe'):
                environment.restore_bundle(archive, root / 'unsafe', config)


if __name__ == '__main__':
    unittest.main()
