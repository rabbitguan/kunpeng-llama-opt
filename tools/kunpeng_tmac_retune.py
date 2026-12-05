#!/usr/bin/env python3
"""Regenerate pinned T-MAC and validate four candidates on official c622f62."""
import argparse
import array
import configparser
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import shlex
import statistics
import struct
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback

import kunpeng_tmac_latest as latest

ROOT = latest.ROOT
sys.path.insert(0, str(ROOT / 'tmac_experiment/scripts'))
import experiment

TMAC_PIN = '7042f8f73330bd083bc1e4bc5ccb3f88a4904aee'
TVM_PIN = '36b9535ff364c484d04b384555106731049f44cd'
SHAPES = {'ffn-down': (14336, 4096), 'kv': (4096, 1024),
          'attention': (4096, 4096), 'ffn-up': (4096, 14336)}  # K, output channels
BMS = [256, 128, 512, 1024]
TARGET = 'llvm -device=arm_cpu -mtriple=aarch64-linux-gnu -mattr=+v8.6a,+fullfp16,+fp-armv8,+neon,+sve,+dotprod,+i8mm'
ISA = 'armv8.6-a+sve+dotprod+i8mm+fp16'
STAGES = ['prefill7'] + [f'decode{i}' for i in range(8)] + ['history512', 'history1024'] + [f'decode_d1024_{i}' for i in range(8)]


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, data):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp-' + str(os.getpid()))
    latest.write(temporary, data)
    temporary.replace(path)


def files_hashes(directory, patterns):
    paths = set()
    for pattern in patterns:
        paths.update(path for path in directory.glob(pattern) if path.is_file())
    return {str(path.relative_to(directory)): latest.digest(path) for path in sorted(paths)}


def git_state(directory):
    def capture(*args):
        return subprocess.check_output(['git', '-C', str(directory), *args]).decode('utf-8', errors='replace')
    return {'commit': capture('rev-parse', 'HEAD').strip(), 'status': capture('status', '--short'),
            'diff': capture('diff', 'HEAD', '--binary')}


def instrument_load(tree):
    path = tree / 'tools/llama-bench/llama-bench.cpp'
    source = path.read_text()
    anchor = '            lmodel = llama_model_load_from_file(inst.model.c_str(), mparams);'
    replacement = ('            const uint64_t retune_load_start = get_time_ns();\n' + anchor + '\n'
                   '            fprintf(stderr, "retune: model_load_and_pack_ms=%.6f\\n", double(get_time_ns() - retune_load_start) / 1e6);')
    if source.count(anchor) != 1:
        raise ValueError('Unrecognized official model-loading call')
    if 'retune_load_start' not in source:
        path.write_text(source.replace(anchor, replacement))


def apply_source_patch(tree, patch, log, env):
    patch_env = dict(env, GIT_CEILING_DIRECTORIES=str(tree.parent.resolve()))
    latest.run(['git', 'apply', patch], log, cwd=tree, env=patch_env)
    latest.run(['git', 'apply', '--reverse', '--check', patch], log, cwd=tree, env=patch_env)


def version(command, env=None):
    return subprocess.check_output([str(value) for value in command], env=env).decode('utf-8', errors='replace').strip()


def cpu_identity():
    fields = {}
    for line in Path('/proc/cpuinfo').read_text().split('\n\n', 1)[0].splitlines():
        key, separator, value = line.partition(':')
        if separator and key.strip() in ('Features', 'CPU implementer', 'CPU architecture', 'CPU variant', 'CPU part', 'CPU revision', 'model name'):
            fields[key.strip()] = value.strip()
    required = {'asimd', 'sve', 'asimddp', 'i8mm', 'fphp', 'asimdhp'}
    if not required.issubset(fields.get('Features', '').split()):
        raise ValueError('Required Kunpeng ISA features are missing: ' + str(sorted(required - set(fields.get('Features', '').split()))))
    return fields


def validate_tvm_worktree(tvm, skipped):
    raw = subprocess.check_output(['git', '-C', str(tvm), 'diff', '--raw', '--no-abbrev', '--no-renames',
                                   '--ignore-submodules=none', '-z', 'HEAD'])
    parts = raw.split(b'\0')
    unexpected = []
    for index in range(0, len(parts) - 1, 2):
        fields = parts[index].decode().split()
        path = parts[index + 1].decode('utf-8', errors='replace')
        # Optional gitlink checkouts do not change the fixed parent tree or core sources.
        if len(fields) == 5 and fields[:2] == [':160000', '160000'] and skipped.get(path) == fields[2]:
            continue
        unexpected.append(path)
    if unexpected:
        raise ValueError('Keep TVM source changes separate from the original B2 baseline: ' + ', '.join(unexpected))


def validate_generator(source):
    changed = subprocess.check_output(['git', '-C', str(source), 'diff', '--name-only', 'HEAD', '--', 'python', 'deploy/compile.py'], text=True).splitlines()
    unexpected = set(changed) - {'python/t_mac/platform.py'}
    if unexpected:
        raise ValueError(f'B2 requires original generator/intrinsics; keep these edits and prepare an isolated environment: {sorted(unexpected)}')
    path = Path('python/t_mac/platform.py')
    original = subprocess.check_output(['git', '-C', str(source), 'show', 'HEAD:' + str(path)])
    if (source / path).read_bytes() != original:
        with tempfile.TemporaryDirectory(prefix='tmac-platform-check-') as temporary:
            target = Path(temporary) / path
            target.parent.mkdir(parents=True)
            target.write_bytes(original)
            subprocess.run(['git', 'apply', str(ROOT / 'tmac_experiment/patches/0001-kunpeng-device.patch')], cwd=temporary, check=True, capture_output=True)
            if (source / path).read_bytes() != target.read_bytes():
                raise ValueError('Platform changes exceed the existing named Kunpeng target patch')
    skipped = read(ROOT / 'tmac_experiment/config.json')['source']['tvm_submodules']['skipped']
    validate_tvm_worktree(source / '3rdparty/tvm', skipped)


def check_generated(directory, ns=(1,)):
    for name in ('kernels.cc', 'kernels.h', 'kcfg.ini'):
        if not (directory / name).is_file():
            raise ValueError(f'Missing generated artifact: {directory / name}')
    cfg = configparser.ConfigParser()
    cfg.read(directory / 'kcfg.ini')
    for k, m in SHAPES.values():
        first = f'qgemm_lut_t1_int8_m{m * 4}_k{k}_n1_b4'
        for n in ns:
            section = f'qgemm_lut_t1_int8_m{m * 4}_k{k}_n{n}_b4'
            fields = {key: cfg.getint(section, key) for key in ('bm', 'simd_n_in', 'simd_n_out', 'kfactor', 'group_size', 'lut_scales_size', 'scales_size', 'n_tile_num')}
            if (fields['bm'] not in BMS or fields['simd_n_in'] != 16 or fields['simd_n_out'] != 8 or
                    fields['kfactor'] != 8 or fields['group_size'] != 32 or fields['lut_scales_size'] != n * k // 32 or
                    fields['scales_size'] != k * m // 32 or fields['n_tile_num'] * fields['bm'] != m * 4):
                raise ValueError(f'Incompatible generated Q4_0 configuration: {section}')
            if any(cfg.getint(section, key) != cfg.getint(first, key) for key in
                   ('bm', 'simd_n_in', 'simd_n_out', 'kfactor', 'group_size', 'scales_size', 'n_tile_num')):
                raise ValueError(f'N kernels do not share one packing layout: {section}')
    header = (directory / 'kernels.h').read_text()
    for n in ns:
        if f'_n{n}_b4(' not in header:
            raise ValueError(f'Generated N={n} declaration is missing')
    source = (directory / 'kernels.cc').read_text()
    if 'TVMBackendParallel' in source or 'TVMBackendAllocWorkspace(' in source:
        raise ValueError('Deployment kernels must use the existing GGML pool and bounded local workspace')
    return files_hashes(directory, ['kernels.*', 'kcfg.ini', 'generator.json'])


def compare_validation(reference, actual, vocab):
    def load(path):
        data = path.read_bytes()
        if len(data) < 8 or struct.unpack('=II', data[:8]) != (0x544d4c47, vocab * len(STAGES)) or len(data) != 8 + vocab * len(STAGES) * 4:
            raise ValueError(f'Invalid validation dimensions: {path}')
        result = array.array('f')
        result.frombytes(data[8:])
        if not all(math.isfinite(value) for value in result):
            raise ValueError(f'Nonfinite logits: {path}')
        return result
    a, b = load(reference), load(actual)
    records = []
    for index, stage in enumerate(STAGES):
        left, right = a[index * vocab:(index + 1) * vocab], b[index * vocab:(index + 1) * vocab]
        norm = sum(x * x for x in left)
        squared = sum((x - y) ** 2 for x, y in zip(left, right))
        error = max(abs(x - y) for x, y in zip(left, right))
        nmse = squared / norm if norm else (0 if squared == 0 else math.inf)
        records.append({'stage': stage, 'nmse': nmse if math.isfinite(nmse) else None, 'max_abs': error,
                        'reference_top1': max(range(vocab), key=left.__getitem__),
                        'candidate_top1': max(range(vocab), key=right.__getitem__),
                        'top1_equal': max(range(vocab), key=left.__getitem__) == max(range(vocab), key=right.__getitem__),
                        'status': 'pass' if nmse <= .001 and error <= 1 else 'failed'})
    return records


def operator_records(path):
    records = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not records:
        raise ValueError(f'Empty operator results: {path}')
    for row in records:
        samples = row['samples_us']
        if (row['status'] != 'pass' or not all(math.isfinite(row[key]) for key in ('nmse', 'max_abs', 'median_graph_us')) or
                row['nmse'] > .0005 or row['max_abs'] > 1 or row['median_graph_us'] <= 0 or len(samples) != 10 or
                any(not math.isfinite(x) or x <= 0 for x in samples)):
            raise ValueError(f'Invalid operator result: {path}')
        if row['weight_mode'] == 'stream' and row['weight_copies'] != 9:
            raise ValueError('Expected exactly nine independently allocated weights')
    return records


def select_schedules(measurements, shapes):
    selected, ranking = {}, {}
    for shape in shapes:
        scores = []
        for bm in BMS:
            runs = [row for row in measurements if row['shape'] == shape and row['bm'] == bm and row['rows'] == 1 and row['weight_mode'] == 'stream']
            if len(runs) != 3:
                continue
            score = statistics.median(row['median_graph_us'] for row in runs)
            scores.append({'bm': bm, 'median_of_three_stream_us': score})
        if not scores:
            raise ValueError(f'No passing deployment-compiler candidate for {shape}')
        ranking[shape] = sorted(scores, key=lambda row: row['median_of_three_stream_us'])
        selected[shape] = ranking[shape][0]['bm']
    return selected, ranking


class Session:
    def __init__(self, args, identity):
        self.args, self.out = args, args.out
        self.manifest_path = self.out / 'manifest.json'
        key = fingerprint(identity)
        if self.out.exists():
            if not args.resume or not self.manifest_path.is_file() or read(self.manifest_path)['identity_sha256'] != key:
                raise ValueError('Result directory exists; use --resume with identical inputs, or choose a new --out')
            self.manifest = read(self.manifest_path)
        else:
            self.out.mkdir(parents=True)
            self.manifest = {'schema': 1, 'status': 'preparing', 'identity_sha256': key, 'identity': identity,
                             'tasks': {}, 'failures': [], 'results': {}, 'server_experiment_completed': False}
        self.save()

    def save(self):
        write(self.manifest_path, self.manifest)

    def task(self, name, command, env, outputs=(), cwd=None, stdout=None):
        log = self.out / (name + '.log')
        outputs = [Path(path) for path in outputs] + [log]
        previous = self.manifest['tasks'].get(name)
        command = list(map(str, command))
        if previous and previous['status'] == 'pass':
            if previous['command'] != command or any(not path.is_file() or latest.digest(path) != previous['outputs'].get(str(path)) for path in outputs):
                raise ValueError(f'Cached task changed; refusing to overwrite: {name}')
            return
        if previous:
            stamp = str(time.time_ns())
            for path in [log, stdout]:
                if path and Path(path).exists():
                    Path(path).rename(str(path) + '.failed-' + stamp)
        record = {'status': 'running', 'command': command, 'cwd': str(cwd) if cwd else None,
                  'start_unix': time.time(), 'env_sha256': fingerprint(env), 'outputs': {}}
        self.manifest['tasks'][name] = record
        self.save()
        print(f'{name}; log: {log}', flush=True)
        try:
            latest.run(command, log, cwd=cwd, env=env, output=stdout)
            record.update(status='pass', outputs={str(path): latest.digest(path) for path in outputs})
        except Exception as error:
            record.update(status='failed', error=str(error))
            lines = log.read_text(errors='replace').splitlines() if log.exists() else []
            matches = [i for i, line in enumerate(lines) if re.search(r'error:|fatal error:|CMake Error|Error:|LLVM ERROR|undefined reference', line)]
            excerpt = lines[max(0, matches[0] - 2):matches[0] + 8] if matches else lines[-15:]
            if excerpt:
                print('\n'.join(excerpt), file=sys.stderr, flush=True)
            raise
        finally:
            record['elapsed_s'] = time.time() - record['start_unix']
            self.save()

    def reject(self, name, error):
        self.manifest['failures'].append({'candidate': name, 'error': str(error), 'traceback': traceback.format_exc()})
        self.save()


def prefix_from_generated(generated, prefix, inireader):
    (prefix / 'include/t-mac').mkdir(parents=True, exist_ok=True)
    (prefix / 'lib/cmake/t-mac').mkdir(parents=True, exist_ok=True)
    for name in ('kernels.h',):
        shutil.copy2(generated / name, prefix / 'include/t-mac' / name)
    shutil.copy2(inireader, prefix / 'include/t-mac/INIReader.h')
    source = (generated / 'kernels.cc').read_text()
    source = latest.half_storage_source(latest.neon_broadcast_source(source))
    (prefix / 'lib/kernels.cc').write_text(source)
    shutil.copy2(generated / 'kcfg.ini', prefix / 'lib/kcfg.ini')
    (prefix / 'lib/cmake/t-mac/TMACConfig.cmake').write_text(latest.tmac_package_config())


def execute(args):
    config = read(ROOT / 'tmac_experiment/config.json')
    original = read(args.baseline / 'manifest.json')
    profile = latest.validate_baseline(original)
    if platform.system() != 'Linux' or platform.machine() != 'aarch64':
        raise ValueError('Execute small/full on Linux AArch64; local --help and unit checks do not run hardware experiments')
    profile = latest.execution_profile(profile, args.allow_host_change, args.numa_node)
    if (profile['batch'], profile['ubatch'], profile['reps'], profile['flash_attn']) != (512, 512, 3, 'on'):
        raise ValueError('Formal baseline must use batch/ubatch=512, repetitions=3, Flash Attention on')
    if profile.get('arm_arch') != ISA:
        raise ValueError(f'Expected the saved Kunpeng ISA {ISA}, got {profile.get("arm_arch")}')
    if args.model:
        profile['model'] = str(args.model)
    model = Path(profile['model'])
    if not model.is_file() or latest.digest(model) != profile['model_sha256']:
        raise ValueError(f'Missing or mismatched baseline GGUF: {model}')
    frozen = read(args.frozen_run / 'manifest.json')
    if frozen.get('commit') != latest.PIN or frozen.get('status') != 'smoke_and_benchmark_pass' or frozen.get('fused_consumer'):
        raise ValueError('--frozen-run must be a successful original generated-only c622f62 experiment')
    old_prefix = args.frozen_run / 'tmac-prefix'
    if latest.digest(old_prefix / 'lib/kernels.cc') != frozen['compiled_kernel_sha256']:
        raise ValueError('Frozen deployed kernels changed')
    for name, path in [('kernels.h', old_prefix / 'include/t-mac/kernels.h'), ('kcfg.ini', old_prefix / 'lib/kcfg.ini')]:
        if latest.digest(path) != frozen['generated_sha256'][name]:
            raise ValueError(f'Frozen artifact changed: {path}')
    if latest.digest(old_prefix / 'include/t-mac/INIReader.h') != frozen['inireader_sha256']:
        raise ValueError('Frozen INIReader changed')
    source = args.tmac_source
    if any(flag in str(profile['toolchain']['env']) for flag in ('-ffast-math', '-Ofast', '-ffinite-math-only', '-funsafe-math-optimizations')):
        raise ValueError('Formal tuning does not allow fast-math or changed numerical rules')
    commits = experiment.verify_source(config, source)
    validate_generator(source)
    if commits['tmac'] != TMAC_PIN or commits['submodules']['3rdparty/tvm'] != TVM_PIN:
        raise ValueError('Pinned T-MAC/TVM versions differ')
    env = os.environ.copy()
    for key in ('CFLAGS', 'CXXFLAGS', 'CPPFLAGS', 'LDFLAGS', 'GGML_TMAC_MULTIROW', 'TMAC_TRACE_DISPATCH', 'TMAC_CHECK_MULTIROW', 'TMAC_GUARD_OUTPUT', 'TMAC_TRACE_PACK'):
        env.pop(key, None)
    for key, value in profile['toolchain']['env'].items():
        if value is None:
            env.pop(key, None)
        else:
            env[key] = value
    for key in ('GOMP_CPU_AFFINITY', 'KMP_AFFINITY', 'OMP_PLACES'):
        env.pop(key, None)
    env.update(TVM_NUM_THREADS='1', OMP_DYNAMIC='FALSE', GGML_FUSED_CPP_SDPA=original.get('fused_sdpa_env', '1'))
    env['OMP_PROC_BIND'] = 'FALSE'
    for key in ('CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER'):
        if version([profile['toolchain'][key], '--version']).splitlines()[0] != profile['toolchain'][key + '_version']:
            raise ValueError(f'Deployment compiler changed: {key}')
    generator_env = env.copy()
    generator_env.update(experiment.source_environment(source, args.llvm_root, env))
    generator_env['PYTHONPATH'] = str(source / 'python') + os.pathsep + generator_env.get('PYTHONPATH', '')
    clang = Path(generator_env['TMAC_LLVM_ROOT']) / 'bin/clang++'
    llvm_version = version([clang, '--version'])
    if '17.0.6' not in llvm_version:
        raise ValueError('This experiment reuses LLVM 17.0.6; no silent toolchain upgrade')
    tvm_info = version([args.python, '-c', 'import json,tvm; print(json.dumps({"version":tvm.__version__,"module":tvm.__file__,"lib":tvm._ffi.base._LIB._name,"libinfo":tvm.support.libinfo()}))'], generator_env)
    tvm_info = json.loads(tvm_info)
    tvm_lib = Path(tvm_info['lib'])
    compiled_pin = tvm_info['libinfo'].get('GIT_COMMIT_HASH', '')
    if re.fullmatch('[0-9a-f]{40}', compiled_pin) and compiled_pin != TVM_PIN:
        raise ValueError('Loaded TVM library was built from a different commit: ' + compiled_pin)
    if not str(Path(tvm_info['module']).resolve()).startswith(str((source / '3rdparty/tvm/python').resolve()) + os.sep):
        raise ValueError('TVM Python module does not match the pinned checkout')
    threads = [32] if args.scope in ('small', 'smoke') else [1, 16, 32]
    cases = ['tg128', 'tg128_d1024'] if args.scope in ('small', 'smoke') else list(latest.CASES)
    if args.multirow and 'pp512' not in cases:
        cases.insert(0, 'pp512')
    shapes = ['kv'] if args.scope == 'smoke' else ['ffn-down', 'kv'] if args.scope == 'small' else list(SHAPES)
    source_state = git_state(source)
    tvm_state = git_state(source / '3rdparty/tvm')
    implementation = files_hashes(ROOT, ['tools/kunpeng_tmac_*.py', 'tmac_experiment/latest/*',
        'tmac_experiment/patches/0003*', 'ggml/src/ggml-cpu/tmac/*', 'tmac_experiment/config.json', 'tmac_experiment/retune.json',
        'tmac_experiment/scripts/smoke_autotvm.py', 'tmac_experiment/scripts/experiment.py'])
    dependency = {'tmac': source_state, 'tvm': tvm_state, 'tmac_python': files_hashes(source, ['python/**/*.py', 'python/**/*.cc', 'python/**/*.h', 'deploy/compile.py']),
                  'hardware': cpu_identity(),
                  'tvm_library_sha256': latest.digest(tvm_lib), 'llvm': llvm_version, 'tvm_info': tvm_info,
                  'generator_python': version([args.python, '--version']), 'python_packages': version([args.python, '-m', 'pip', 'freeze', '--all'], generator_env), 'cmake': version(['cmake', '--version']), 'target': TARGET, 'isa': ISA,
                  'toolchain': profile['toolchain'], 'implementation': implementation}
    identity = {'scope': args.scope, 'profile': profile, 'baseline_commit': latest.PIN, 'selector_patch':
                latest.digest(args.baseline / 'q4-4x4.patch') if original.get('upstream_selector_modified') else None,
                'frozen': frozen, 'dependency': dependency, 'bms': BMS[:args.trials], 'multirow': args.multirow,
                'threads': threads, 'cases': cases, 'shapes': shapes, 'project': git_state(ROOT),
                'protocol': {'warmup_operator': 3, 'samples_operator': 10, 'interleaved_rounds': 3, 'model_reps': 3,
                             'operator_nmse_limit': .0005, 'model_nmse_limit': .001, 'max_abs_limit': 1,
                             'thread_binding': 'numactl; OMP_PROC_BIND=FALSE; TVM_BIND_THREADS=0 for AutoTVM',
                             'online_table_in_timing': True, 'pack_and_load_outside_throughput': True}}
    session = Session(args, identity)
    args._session_started = True
    out = args.out
    session.manifest.update(status='running', limitations=['small is a subset, not full validation',
        'N=8 schedule shares N=1 bm/kfactor; N=8 bn is fixed at 8, not independently tuned',
        'manual candidate uses the frozen BM=256 layout; this is not an ablation on tuned schedules',
        'synthetic operator weights have identical values at nine independent addresses',
        'fixed teacher-forced tokens are not perplexity evaluation'])
    session.save()
    env['GIT_CEILING_DIRECTORIES'] = str(out)

    def affinity(count):
        return ['numactl', '--physcpubind=' + ','.join(map(str, profile['cpus'][:count])), f'--membind={profile["node"]}']

    session.task('topology', ['lscpu'], env, [out / 'topology.txt'], stdout=out / 'topology.txt')
    session.task('numa', [*affinity(32), 'true'], env)
    probe = out / 'isa-probe.c'
    probe.write_text('#include <arm_sve.h>\n#include <stdio.h>\nint main(void) { printf("%llu\\n", (unsigned long long)svcntb()); return 0; }\n')
    session.task('isa-build', [profile['toolchain']['CMAKE_C_COMPILER'], '-O2', '-march=' + ISA, probe, '-o', out / 'isa-probe'], env, [out / 'isa-probe'])
    session.task('isa-check', [*affinity(1), out / 'isa-probe'], env, [out / 'sve-bytes.txt'], stdout=out / 'sve-bytes.txt')
    if (out / 'sve-bytes.txt').read_text().strip() != '32':
        raise ValueError('Expected the verified 256-bit SVE host; refusing an unrecorded hardware change')
    session.manifest['hardware'] = {'sve_bytes': 32, 'lscpu_sha256': latest.digest(out / 'topology.txt'),
                                   'allowed_cpus': sorted(os.sched_getaffinity(0)), 'cgroup': Path('/proc/self/cgroup').read_text()}
    session.save()
    archive = out / 'official-source.tar'
    if not archive.exists():
        if args.official_archive:
            shutil.copy2(args.official_archive, archive)
        else:
            latest.run(['git', '-C', original['source'], 'archive', '--format=tar', '--output', archive, latest.PIN], out / 'archive.log')
    # A locally supplied tar must exactly match the official Git archive.
    expected_archive = out / 'official-verify.tar'
    latest.run(['git', '-C', original['source'], 'archive', '--format=tar', '--output', expected_archive, latest.PIN], out / 'archive.log')
    if latest.digest(archive) != latest.digest(expected_archive):
        raise ValueError('Official source archive is not the exact pinned Git archive')
    expected_archive.unlink()
    trees = {}
    for name in ('native', 'tmac'):
        tree = out / (name + '-source')
        stamp = tree / '.retune-source.json'
        if tree.exists() and not stamp.exists():
            tree.rename(str(tree) + '.interrupted-' + str(time.time_ns()))
        if not tree.exists():
            tree.mkdir()
            latest.run(['tar', '-xf', archive, '-C', tree], out / 'archive.log')
            if original.get('upstream_selector_modified'):
                apply_source_patch(tree, args.baseline / 'q4-4x4.patch', out / 'archive.log', env)
            if name == 'tmac':
                apply_source_patch(tree, latest.PATCH, out / 'archive.log', env)
            instrument_load(tree)
            write(stamp, {'hashes': files_hashes(tree, ['**/*'])})
        for relative, checksum in read(stamp)['hashes'].items():
            if latest.digest(tree / relative) != checksum:
                raise ValueError(f'Prepared source changed; refusing stale build reuse: {tree / relative}')
        trees[name] = tree
    metadata_build = out / 'metadata-build'
    session.task('metadata-configure', ['cmake', '-S', ROOT / 'tmac_experiment/latest', '-B', metadata_build,
        f'-DLLAMA_SOURCE={trees["native"]}', '-DGGML_TMAC=OFF', '-DGGML_NATIVE=OFF', '-DCMAKE_BUILD_TYPE=Release',
        '-DBUILD_SHARED_LIBS=OFF', '-DGGML_BLAS=OFF', '-DGGML_CPU_KLEIDIAI=OFF', '-DLLAMA_CURL=OFF',
        *[f'-D{key}={profile["toolchain"][key]}' for key in ('CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER')]], env,
        [metadata_build / 'CMakeCache.txt'])
    session.task('metadata-build', ['cmake', '--build', metadata_build, '--target', 'tmac-model-metadata', '--parallel', args.jobs], env,
                 [metadata_build / 'tmac-model-metadata'])
    session.task('model-shapes', [metadata_build / 'tmac-model-metadata', model], env,
                 [out / 'model-shapes.json'], stdout=out / 'model-shapes.json')
    backend = out / 'tuned-backend.cpp'
    backend.write_text((ROOT / 'ggml/src/ggml-cpu/tmac/tmac.cpp').read_text())
    (out / 'fused.h').write_text((ROOT / 'ggml/src/ggml-cpu/tmac/fused.h').read_text())
    manual = out / 'manual-backend.cpp'
    manual.write_text(latest.paired_backend_source((ROOT / 'ggml/src/ggml-cpu/tmac/tmac.cpp').read_text(), 'neon16'))
    builds = {}
    prefixes = {}

    def build(name, generated=None, multi=False, manual_mode=False, operator_only=False):
        prefix = out / (name + '-prefix')
        if generated:
            prefix_from_generated(generated, prefix, old_prefix / 'include/t-mac/INIReader.h')
        elif name != 'native':
            shutil.copytree(old_prefix, prefix, dirs_exist_ok=True)
            (prefix / 'lib/cmake/t-mac/TMACConfig.cmake').write_text(latest.tmac_package_config())
        prefixes[name] = prefix
        build_dir = out / (name + '-build')
        tree = trees['native' if name == 'native' else 'tmac']
        flags = ['-DCMAKE_BUILD_TYPE=Release', '-DBUILD_SHARED_LIBS=OFF', '-DCMAKE_EXPORT_COMPILE_COMMANDS=ON',
                 '-DGGML_CCACHE=OFF', '-DGGML_OPENMP=ON', '-DGGML_CPU_REPACK=ON', '-DGGML_BLAS=OFF',
                 '-DGGML_CPU_KLEIDIAI=OFF', '-DLLAMA_CURL=OFF', '-DGGML_NATIVE=OFF', '-DGGML_CPU_ARM_ARCH=' + ISA,
                 f'-DLLAMA_SOURCE={tree}', f'-DGGML_TMAC={"OFF" if name == "native" else "ON"}',
                 f'-DTMAC_FUSED={"ON" if manual_mode else "OFF"}', f'-DTMAC_MULTIROW={"ON" if multi else "OFF"}']
        flags += [f'-D{key}={profile["toolchain"][key]}' for key in ('CMAKE_C_COMPILER', 'CMAKE_CXX_COMPILER')]
        if name != 'native':
            flags += latest.tmac_package_flags(prefix)
        if manual_mode or generated:
            flags += [f'-DTMAC_DIAGNOSTIC_BACKEND_SOURCE={manual if manual_mode else backend}']
        session.task(name + '-configure', ['cmake', '-S', ROOT / 'tmac_experiment/latest', '-B', build_dir, *flags], env,
                     [build_dir / 'CMakeCache.txt'])
        targets = ['tmac-latest-check'] if operator_only else ['llama-bench', 'tmac-latest-logits', 'tmac-latest-check']
        if manual_mode:
            targets.append('tmac-fused-check')
        products = [build_dir / 'tmac-latest-check', build_dir / 'compile_commands.json']
        if not operator_only:
            products += [build_dir / 'bin/llama-bench', build_dir / 'tmac-latest-logits']
        session.task(name + '-build', ['cmake', '--build', build_dir, '--target', *targets, '--parallel', args.jobs], env, products)
        builds[name] = build_dir
        session.manifest.setdefault('deployment', {})[name] = {
            'source_tree_sha256': latest.digest(tree / '.retune-source.json'),
            'prefix_sha256': files_hashes(prefix, ['include/**/*', 'lib/kernels.cc', 'lib/kcfg.ini', 'lib/cmake/**/*']) if name != 'native' else {},
            'consumer_sha256': latest.digest(manual if manual_mode else backend) if generated or manual_mode else latest.digest(tree / 'ggml/src/ggml-cpu/tmac/tmac.cpp') if name != 'native' else None,
            'half_storage': latest.compiled_half_storage(build_dir / 'CMakeCache.txt') if name != 'native' else None,
            'kernel_N': [1, 8] if multi else [1], 'layout': 'sve256_pair_k_v1' if manual_mode else 'generated_bm_si_so_kfactor_v1',
            'threadpool': 'GGML only; generated tile is t1; no linked TVM runtime',
            'compiler': profile['toolchain'], 'online_table_in_timing': True}
        session.save()
        if name in ('frozen', 'tuned', 'tuned_n8'):
            commands = read(build_dir / 'compile_commands.json')
            entry, = [row for row in commands if Path(row['file']).name == 'kernels.cc']
            command = entry.get('arguments') or shlex.split(entry['command'])
            filtered, index = [], 0
            while index < len(command):
                value = command[index]
                if value in ('-o', '-MF', '-MT', '-MQ'):
                    index += 2
                    continue
                if value not in ('-c', '-MD', '-MMD'):
                    filtered.append(value)
                index += 1
            session.task(name + '-assembly', [*filtered, '-S', '-fverbose-asm', '-o', out / (name + '.s')], env,
                         [out / (name + '.s')], cwd=entry['directory'])

    def variant_env(name, trace=False):
        selected_env = env.copy()
        selected_env['TMAC_KCFG_FILE'] = str(prefixes[name] / 'lib/kcfg.ini')
        selected_env['TMAC_TRACE_PACK'] = '1'
        if trace:
            selected_env['TMAC_TRACE_DISPATCH'] = '1'
            selected_env['TMAC_CHECK_MULTIROW'] = '1'
            selected_env['TMAC_GUARD_OUTPUT'] = '1'
        return selected_env

    def op_run(name, shape, count, round_id, stream=True, trace=False):
        k, m = SHAPES[shape]
        tag = f'op-{name}-{shape}-t{count}-r{round_id}-{"nine" if stream else "hot"}'
        command = [*affinity(count), builds[name] / 'tmac-latest-check', '--bench-native' if name == 'native' else '--bench-tmac',
                   count, out / (tag + '.bin'), '--shape', k, m]
        if stream:
            command.append('--nine-weights')
        op_env = dict(variant_env(name, trace), OMP_NUM_THREADS=str(count))
        op_env['TMAC_STRICT_LUT_NMSE'] = '1'
        if args.multirow:
            op_env['TMAC_CHECK_MULTIROW'] = '1'
            op_env['TMAC_GUARD_OUTPUT'] = '1'
        session.task(tag, command, op_env, [out / (tag + '.jsonl'), out / (tag + '.bin')], stdout=out / (tag + '.jsonl'))
        rows = operator_records(out / (tag + '.jsonl'))
        if name != 'native':
            checker = latest.neon16_dispatch if name == 'current_manual' else latest.dispatch
            checker(out / (tag + '.log'), count)
        if trace and name == 'tuned_n8' and not stream:
            text = (out / (tag + '.log')).read_text(errors='replace')
            if 'kernel_N=8' not in text or 'rows=9' not in text or 'fallback=row_tail' not in text:
                raise ValueError('N=8 or its row tail was not executed by the operator')
        return [dict(row, variant=name, shape=shape, round=round_id,
                     allocation_mode='nine_allocated' if stream else 'single_allocated') for row in rows]

    generation_base = {'target': TARGET, 'clang': str(clang), 'clang_options': ['-O3', '-std=c++17', '-march=' + ISA,
                       '-mllvm', '-inline-threshold=10000'], 'quantization': config['quantization'], 'dependencies': dependency}
    cache = args.cache
    cache.mkdir(parents=True, exist_ok=True)

    def generate(choices, ns):
        request = dict(generation_base, ns=ns, shapes=[{'K': k, 'M': m, 'bm': choices[shape]} for shape, (k, m) in SHAPES.items()])
        key = fingerprint(request)
        directory = cache / key
        state = directory / 'artifact.json'
        if state.exists():
            saved = read(state)
            if saved.get('status') == 'exported' and saved.get('key') == key:
                if check_generated(directory, ns) != saved['hashes']:
                    raise ValueError(f'Cached generated artifact changed: {directory}')
                return directory
        directory.mkdir(parents=True, exist_ok=True)
        write(directory / 'request.json', request)
        tag = 'generate-' + key[:16]
        try:
            session.task(tag, [*affinity(1), args.python, ROOT / 'tools/kunpeng_tmac_codegen.py', '--source', source,
                              '--request', directory / 'request.json', '--out', directory], generator_env,
                         [directory / 'kernels.cc', directory / 'kernels.h', directory / 'kcfg.ini', directory / 'generator.json'])
            hashes = check_generated(directory, ns)
            write(state, {'status': 'exported', 'key': key, 'hashes': hashes,
                                'request': request, 'correctness': 'pending deployment checks'})
            return directory
        except Exception as error:
            write(state, {'status': 'failed', 'key': key, 'error': str(error), 'request': request})
            raise

    search_dir = out / 'autotvm'
    search_dir.mkdir(exist_ok=True)
    search_request = dict(generation_base, ns=[1, 8] if args.multirow else [1],
        bms=BMS[:args.trials], trials=args.trials, tune_threads=32,
        shapes=[{'K': SHAPES[shape][0], 'M': SHAPES[shape][1], 'bm': 256} for shape in shapes])
    write(out / 'autotvm-request.json', search_request)
    if args.reuse_search:
        previous_request = read(args.reuse_search / 'autotvm-request.json')
        for key in ('dependencies', 'target', 'clang', 'clang_options', 'quantization', 'tune_threads'):
            if previous_request[key] != search_request[key]:
                raise ValueError(f'Cannot reuse AutoTVM records with different {key}')
        if previous_request['bms'] != search_request['bms'][:len(previous_request['bms'])]:
            raise ValueError('Search-space indices changed; refusing incompatible AutoTVM records')
        for path in (args.reuse_search / 'autotvm').glob('*.autotvm.log'):
            destination = search_dir / path.name
            if not destination.exists():
                shutil.copy2(path, destination)
    search_env = dict(generator_env, TVM_NUM_THREADS='32', TVM_BIND_THREADS='0', OMP_NUM_THREADS='32')
    raw_logs = [search_dir / f'qgemm_lut_t32_int8_m{row["M"] * 4}_k{row["K"]}_n{n}_b4.autotvm.log'
                for row in search_request['shapes'] for n in search_request['ns']]
    session.task('autotvm-search', [*affinity(32), args.python, ROOT / 'tools/kunpeng_tmac_codegen.py', '--action', 'search',
        '--source', source, '--request', out / 'autotvm-request.json', '--out', search_dir], search_env,
        [search_dir / 'summary.json', search_dir / 'search-manifest.json', *raw_logs])
    autotvm_summary = read(search_dir / 'summary.json')
    if not all(any(row['K'] == SHAPES[shape][0] and row['M'] == SHAPES[shape][1] and row['N'] == 1 and row['ranking'] for row in autotvm_summary) for shape in shapes):
        raise ValueError('A requested N=1 shape has no successful AutoTVM candidate; keep raw errors and repair the environment first')
    if args.stage == 'search':
        session.manifest.update(status='autotvm_search_pass', server_experiment_completed=False,
                                pending='GCC export, operator and model validation')
        session.save()
        return
    tuning_rows = []
    candidates = []
    if args.stage == 'benchmark':
        selected = read(out / 'selected.json')
        choices, ranking = selected['choices'], selected['ranking']
        tuning_rows = read(out / 'tuning-records.json')
    else:
        for bm in BMS[:args.trials]:
            name = f'search_bm{bm}'
            try:
                generated = generate({shape: bm for shape in SHAPES}, [1])
                build(name, generated, operator_only=True)
                candidates.append((name, bm))
            except Exception as error:
                session.reject(name, error)
        if not candidates:
            raise ValueError('No generated candidate compiled; see failures and generation/build logs')
        # The order reverses in round 1. Search uses the deployment compiler and existing GGML pool.
        for round_id in range(3):
            for shape in shapes:
                for name, bm in (candidates if round_id % 2 == 0 else candidates[::-1]):
                    if not any(row['K'] == SHAPES[shape][0] and row['M'] == SHAPES[shape][1] and row['N'] == 1 and
                               any(candidate['bm'] == bm for candidate in row['ranking']) for row in autotvm_summary):
                        continue
                    try:
                        tuning_rows += [dict(row, bm=bm) for row in op_run(name, shape, 32, 'search' + str(round_id))]
                    except Exception as error:
                        session.reject(f'{name}-{shape}', error)
            write(out / 'tuning-records.json', tuning_rows)
        choices, ranking = select_schedules(tuning_rows, shapes)
        choices = {shape: choices.get(shape, 256) for shape in SHAPES}
        write(out / 'selected.json', {'choices': choices, 'ranking': ranking, 'searched_shapes': shapes,
                     'objective': 'median of 3 interleaved nine-weight graph medians, N=1, 32 threads',
                     'budget': {'maximum_bm_candidates_per_shape': args.trials, 'rounds': 3, 'samples_per_round': 10},
                     'space': {'bm': BMS[:args.trials], 'bn': [8], 'kfactor': [8]},
                     'scope': args.scope, 'unsearched_shapes': [shape for shape in SHAPES if shape not in shapes]})
    selected_generated = generate(choices, [1])
    multi_generated = None
    if args.multirow:
        try:
            multi_generated = generate(choices, [1, 8])
            shutil.copytree(multi_generated, out / 'generated-n8', dirs_exist_ok=True)
        except Exception as error:
            session.reject('tuned_n8-generation', error)
    shutil.copytree(selected_generated, out / 'generated', dirs_exist_ok=True)
    with tarfile.open(out / 'generated-artifacts.tar.gz', 'w:gz') as package:
        package.add(out / 'generated', arcname='generated')
        if multi_generated:
            package.add(out / 'generated-n8', arcname='generated-n8')
        for name in ('selected.json', 'tuning-records.json'):
            package.add(out / name, arcname=name)
    if args.stage == 'tune':
        session.manifest.update(status='tuning_export_pass' if not args.multirow or multi_generated else 'tuning_export_partial', server_experiment_completed=False,
                                pending='same-round final operator and model validation')
        session.save()
        return
    if args.scope == 'smoke':
        build('smoke', multi_generated or selected_generated, multi=bool(multi_generated), operator_only=True)
        smoke_rows = op_run('smoke', 'kv', 32, 'smoke', stream=False, trace=args.multirow)
        write(out / 'smoke-correctness.json', smoke_rows)
        if args.multirow and 'kernel_N=8' not in (out / 'op-smoke-kv-t32-rsmoke-hot.log').read_text(errors='replace'):
            raise ValueError('Smoke did not execute the generated N=8 consumer')
        session.manifest.update(status='smoke_pass', server_experiment_completed=False,
                                pending='small/full model validation and final four-way comparison')
        session.save()
        return
    variants = []
    for name in ['native', 'frozen', 'tuned', 'current_manual'] + (['tuned_n8'] if args.multirow else []):
        try:
            if name == 'tuned_n8' and not multi_generated:
                raise ValueError('N=8 generation failed; N=1 candidates continue independently')
            build(name, multi_generated if name == 'tuned_n8' else selected_generated if name == 'tuned' else None,
                  multi=name == 'tuned_n8', manual_mode=name == 'current_manual')
            if name == 'current_manual':
                session.task('manual-bitwise-check', [*affinity(1), builds[name] / 'tmac-fused-check'], variant_env(name),
                             [out / 'manual-bitwise.json'], stdout=out / 'manual-bitwise.json')
                if read(out / 'manual-bitwise.json') != {'status': 'pass', 'cases': 50, 'bitwise_equal': True}:
                    raise ValueError('Existing manual bitwise/tail guard failed')
            variants.append(name)
        except Exception as error:
            session.reject(name, error)
            if name == 'native':
                raise
    correctness = []
    passing = []
    for name in variants:
        try:
            for count in threads:
                for flash in ('off', 'on'):
                    tag = f'logits-{name}-fa{flash}-t{count}'
                    session.task(tag, [*affinity(count), builds[name] / 'tmac-latest-logits', model, out / (tag + '.bin'),
                                      '--validation', flash, count], dict(variant_env(name, name == 'tuned_n8'), OMP_NUM_THREADS=str(count)), [out / (tag + '.bin')])
                    actual = out / (tag + '.bin')
                    count_values = struct.unpack('=II', actual.read_bytes()[:8])[1]
                    if count_values % len(STAGES):
                        raise ValueError('Invalid model validation record count')
                    reference = out / f'logits-native-fa{flash}-t{count}.bin'
                    rows = compare_validation(reference, actual, count_values // len(STAGES))
                    correctness += [dict(row, variant=name, threads=count, flash_attn=flash) for row in rows]
                    write(out / 'correctness.json', correctness)
                    if any(row['status'] != 'pass' for row in rows):
                        raise ValueError('Model NMSE/max-abs gate failed; this candidate is excluded from model performance')
                    if name != 'native':
                        checker = latest.neon16_dispatch if name == 'current_manual' else latest.dispatch
                        checker(out / (tag + '.log'), count)
                    if name == 'tuned_n8':
                        text = (out / (tag + '.log')).read_text(errors='replace')
                        if not re.search(r'rows=512 kernel_N=8 hits=[1-9][0-9]* ', text):
                            raise ValueError('Model did not execute N=8 during history prefill')
            passing.append(name)
        except Exception as error:
            session.reject(name, error)
            if name == 'native':
                raise
    operator_rows = []
    op_passing = list(variants)
    for count in threads:
        for shape in shapes:
            for round_id in range(3):
                for name in (list(op_passing) if round_id % 2 == 0 else list(reversed(op_passing))):
                    try:
                        operator_rows += op_run(name, shape, count, round_id)
                        if args.multirow:
                            operator_rows += op_run(name, shape, count, round_id, stream=False, trace=True)
                    except Exception as error:
                        session.reject(name + '-operator', error)
                        if name == 'native':
                            raise
                        if name in passing:
                            passing.remove(name)
                        op_passing.remove(name)
                write(out / 'operator-results.json', operator_rows)
    # Preserve both finalists and all three interleaved deployment-compiler retests.
    finalists = {shape: ranking[shape][:2] for shape in ranking}
    write(out / 'search-finalists.json', finalists)
    model_rows = []
    for count in threads:
        for case in cases:
            pp, tg, depth = latest.CASES[case]
            for round_id in range(3):
                for name in (list(passing) if round_id % 2 == 0 else list(reversed(passing))):
                    tag = f'bench-{name}-{case}-t{count}-r{round_id}'
                    bench_env = variant_env(name)
                    bench_env['OMP_NUM_THREADS'] = str(count)
                    # Each interleaved round retains the original three-sample protocol.
                    try:
                        session.task(tag, [*affinity(count), builds[name] / 'bin/llama-bench', '-m', model, '-ngl', 0,
                            '-fa', 'on', '-ctk', 'f16', '-ctv', 'f16', '-b', 512, '-ub', 512, '-t', count, '-lm', 'mmap',
                            '-p', pp, '-n', tg, '-d', depth, '-r', 3, '-o', 'json', '-v'], bench_env,
                            [out / (tag + '.json')], stdout=out / (tag + '.json'))
                        records = read(out / (tag + '.json'))
                        if len(records) != 1 or tuple(records[0][key] for key in ('n_threads', 'n_prompt', 'n_gen', 'n_depth')) != (count, pp, tg, depth):
                            raise ValueError('Benchmark case mismatch')
                        row = records[0]
                        if len(row['samples_ts']) != 3 or len(row['samples_ns']) != 3 or any(not math.isfinite(x) or x <= 0 for x in row['samples_ts']) or not math.isfinite(row['avg_ts']) or row['avg_ts'] <= 0:
                            raise ValueError('Missing raw model sample or invalid throughput')
                        if name != 'native':
                            checker = latest.neon16_dispatch if name == 'current_manual' else latest.dispatch
                            checker(out / (tag + '.log'), count)
                        model_rows.append({'variant': name, 'case': case, 'threads': count, 'round': round_id,
                                           'tps': row['avg_ts'], 'samples_ns': row['samples_ns'], 'samples_ts': row['samples_ts']})
                        write(out / 'model-results.json', model_rows)
                    except Exception as error:
                        session.reject(tag, error)
                        if name == 'native':
                            raise
                        passing.remove(name)
    comparisons = []
    for count in threads:
        for case in cases:
            means = {name: statistics.mean(row['tps'] for row in model_rows if row['threads'] == count and row['case'] == case and row['variant'] == name) for name in passing}
            for candidate in passing:
                for reference in ('native', 'frozen', 'current_manual', 'tuned'):
                    if reference in means and reference != candidate:
                        comparisons.append({'level': 'model', 'case': case, 'threads': count, 'candidate': candidate,
                            'reference': reference, 'candidate_tps': means[candidate], 'reference_tps': means[reference],
                            'candidate_tps_over_reference_tps': means[candidate] / means[reference]})
    op_groups = {(row['shape'], row['threads'], row['rows'], row['weight_mode'], row['allocation_mode']) for row in operator_rows}
    for shape, count, n, weight_mode, allocation in sorted(op_groups):
        values = {}
        for name in op_passing:
            samples = [row['median_graph_us'] for row in operator_rows if (row['shape'], row['threads'], row['rows'], row['weight_mode'], row['allocation_mode'], row['variant']) == (shape, count, n, weight_mode, allocation, name)]
            if len(samples) == 3:
                values[name] = statistics.median(samples)
        for candidate in values:
            for reference in ('native', 'frozen', 'current_manual', 'tuned'):
                if reference in values and reference != candidate:
                    comparisons.append({'level': 'operator', 'shape': shape, 'threads': count, 'N_actual': n, 'weight_mode': weight_mode,
                        'allocation_mode': allocation,
                        'candidate': candidate, 'reference': reference, 'candidate_us': values[candidate], 'reference_us': values[reference],
                        'candidate_us_over_reference_us': values[candidate] / values[reference]})
    write(out / 'comparison.json', comparisons)
    if latest.digest(model) != profile['model_sha256']:
        raise ValueError('Model changed during the experiment')
    complete = set(passing) == set(variants) and len(variants) == (5 if args.multirow else 4)
    session.manifest.update(status=('small_pass' if args.scope == 'small' else 'full_pass') if complete else 'completed_with_rejections',
        server_experiment_completed=True, passing_model_candidates=passing, compiled_candidates=variants,
        generated_sha256=check_generated(out / 'generated', [1]),
        generated_n8_sha256=check_generated(out / 'generated-n8', [1, 8]) if multi_generated else None,
        comparisons='comparison.json', correctness='correctness.json', results={'operators': 'operator-results.json', 'model': 'model-results.json'},
        ablation_status='not_run: current_manual uses frozen layout; no claim of additive manual benefit on tuned layout')
    session.save()


def package_results(out):
    manifest = read(out / 'manifest.json')
    costs, dispatches = [], []
    for name, task in manifest.get('tasks', {}).items():
        path = out / (name + '.log')
        text = path.read_text(errors='replace') if path.is_file() else ''
        load = re.findall(r'retune: model_load_and_pack_ms=([0-9.]+)', text)
        packing = re.findall(r'tmac: pack_cost tensor=\S+ elapsed_ms=([0-9.]+)', text)
        setup = re.findall(r'operator: offline_weight_upload_pack_verify_ms=([0-9.]+) allocated_weight_buffer_bytes=([0-9]+)', text)
        costs.append({'task': name, 'status': task['status'], 'wall_s': task.get('elapsed_s'),
                      'model_load_and_pack_ms': [float(x) for x in load],
                      'tmac_pack_ms': sum(map(float, packing)) if packing else None,
                      'operator_offline_setup': [{'upload_pack_verify_ms': float(ms), 'allocated_bytes': int(size)} for ms, size in setup]})
        records = re.findall(r'tmac: dispatch tensor=(\S+) rows=(\d+) kernel_N=(\d+) hits=(\d+) tail_N1_hits=(\d+) fallback=(\S+) threads=(\d+)', text)
        if records:
            dispatches.append({'task': name, 'scope': 'untimed correctness calls; detailed trace disabled for timed samples',
                              'N8_tile_hits': sum(int(row[3]) for row in records if row[2] == '8'),
                              'tail_N1_tile_hits': sum(int(row[4]) for row in records),
                              'fallback_reasons': sorted({row[5] for row in records}),
                              'actual_rows': sorted({int(row[1]) for row in records}), 'events': len(records)})
    write(out / 'costs.json', costs)
    write(out / 'dispatch-counts.json', dispatches)
    with tarfile.open(out / 'retune-results.tar.gz', 'w:gz') as package:
        for path in sorted(out.rglob('*')):
            if path.is_file() and not any(part.startswith(('native-source', 'tmac-source')) for part in path.relative_to(out).parts):
                if path.suffix in ('.log', '.json', '.jsonl', '.csv', '.ini', '.h', '.cc', '.cpp', '.txt', '.c', '.patch', '.s') or '.failed-' in path.name or '.interrupted-' in path.name or path.name == 'generated-artifacts.tar.gz':
                    package.add(path, arcname=str(path.relative_to(out)))
    print(f'Return this archive: {out / "retune-results.tar.gz"}', flush=True)


def main():
    config = read(ROOT / 'tmac_experiment/config.json')['paths']
    preparser = argparse.ArgumentParser(add_help=False)
    preparser.add_argument('--config', type=Path, default=ROOT / 'tmac_experiment/retune.json')
    defaults = read(preparser.parse_known_args()[0].config)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT / 'tmac_experiment/retune.json')
    parser.add_argument('scope', choices=('smoke', 'small', 'full'))
    parser.add_argument('--stage', choices=('all', 'search', 'tune', 'benchmark', 'export'), default='all')
    parser.add_argument('--baseline', type=Path, default=Path(os.path.expandvars(defaults['baseline'])), help='official c622f62 Q4 baseline result directory; defaults from --config')
    parser.add_argument('--frozen-run', type=Path, default=Path(os.path.expandvars(defaults['frozen_run'])), help='completed generated-only c622f62 run; defaults from --config')
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--tmac-source', type=Path, default=Path(config['tmac_root']) / 'source')
    parser.add_argument('--python', type=Path, default=Path(config['tmac_root']) / 'venv/bin/python')
    parser.add_argument('--llvm-root', type=Path)
    parser.add_argument('--cache', type=Path, default=Path(config['tmac_root']) / 'retune-cache-v1')
    parser.add_argument('--official-archive', type=Path, help='optional exact git archive of official c622f62')
    parser.add_argument('--model', type=Path, help='override saved model path, preserving its hash')
    parser.add_argument('--numa-node', type=int, default=defaults['numa_node'])
    parser.add_argument('--allow-host-change', action='store_true')
    parser.add_argument('--multirow', action='store_true', help='also export N=8 and validate genuine multirow dispatch')
    parser.add_argument('--trials', type=int, choices=range(1, 5), default=4, help='finite AutoTVM budget per shape/N, maximum four supported bm schedules')
    parser.add_argument('--jobs', type=int, default=4)
    parser.add_argument('--resume', action='store_true', help='reuse successful stages only when commands, inputs and hashes match')
    parser.add_argument('--reuse-search', type=Path, help='copy compatible AutoTVM journals from this previous result directory')
    args = parser.parse_args()
    if args.scope == 'smoke':
        args.trials = 1
    if args.jobs < 1 or args.numa_node is not None and args.numa_node < 0:
        parser.error('--jobs must be positive and --numa-node must be nonnegative')
    for key in ('baseline', 'frozen_run', 'out', 'tmac_source', 'python', 'cache', 'llvm_root', 'model', 'official_archive', 'reuse_search'):
        if getattr(args, key) is not None:
            path = getattr(args, key)
            # Resolving the executable symlink bypasses pyvenv.cfg and its packages.
            setattr(args, key, path.absolute() if key == 'python' else path.resolve())
    if args.out.exists() and not args.resume and args.stage != 'export':
        parser.error('--out exists; choose a new directory or explicitly --resume')
    try:
        if args.stage == 'export':
            if not (args.out / 'manifest.json').is_file():
                raise ValueError('No existing experiment to export')
            return 0
        execute(args)
        return 0 if read(args.out / 'manifest.json')['status'] in ('smoke_pass', 'small_pass', 'full_pass', 'autotvm_search_pass', 'tuning_export_pass') else 2
    except Exception as error:
        print(f'Failed: {error}', file=sys.stderr, flush=True)
        if getattr(args, '_session_started', False):
            write(args.out / ('failure-' + str(time.time_ns()) + '.json'), {'error': str(error), 'traceback': traceback.format_exc()})
            manifest_path = args.out / 'manifest.json'
            if manifest_path.is_file():
                manifest = read(manifest_path)
                if manifest['status'] == 'running':
                    manifest.update(status='failed', server_experiment_completed=False, error=str(error))
                    write(manifest_path, manifest)
        return 1
    except KeyboardInterrupt:
        print('Interrupted; keep this directory and rerun with --resume', file=sys.stderr)
        return 130
    finally:
        if (getattr(args, '_session_started', False) or args.stage == 'export') and (args.out / 'manifest.json').exists():
            package_results(args.out)


if __name__ == '__main__':
    sys.exit(main())
