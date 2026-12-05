#!/usr/bin/env python3
"""Check/reuse TVM, prepare an isolated environment, or transfer pinned dependencies."""
import argparse
import copy
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import tarfile
import time

import kunpeng_tmac_latest as latest

ROOT = latest.ROOT
sys.path.insert(0, str(ROOT / 'tmac_experiment/scripts'))
import experiment

TARGET = 'llvm -device=arm_cpu -mtriple=aarch64-linux-gnu -mattr=+v8.6a,+fullfp16,+fp-armv8,+neon,+sve,+dotprod,+i8mm'
LLVM_NAME = 'clang+llvm-17.0.6-aarch64-linux-gnu.tar.xz'


def repositories(config):
    spec = config['source']
    result = [('source', spec['commit'], spec['url'])]
    # These URLs are the .gitmodules entries at the pinned T-MAC/TVM revisions.
    urls = {'3rdparty/llama.cpp': 'https://github.com/kaleid-liner/llama.cpp.git',
            '3rdparty/tvm': 'https://github.com/apache/tvm.git',
            '3rdparty/dlpack': 'https://github.com/dmlc/dlpack.git',
            '3rdparty/dmlc-core': 'https://github.com/dmlc/dmlc-core.git',
            '3rdparty/rang': 'https://github.com/agauniyal/rang.git'}
    result += [('source/' + path, pin, urls[path]) for path, pin in spec['required_submodules'].items()]
    result += [('source/3rdparty/tvm/' + path, pin, urls[path]) for path, pin in spec['tvm_submodules']['required'].items()]
    return result


def dependency_bundle(args, config):
    args.out.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out / 'dependencies.json'
    if manifest_path.exists():
        raise ValueError('A dependency bundle already exists here; choose a new --out')
    rows = []
    for index, (relative, pin, url) in enumerate(repositories(config)):
        work = args.out / ('git-' + str(index))
        if not work.exists():
            latest.run(['git', 'init', work], args.out / 'bundle.log')
        reuse = args.source if relative == 'source' else args.source / Path(relative).relative_to('source') if args.source else None
        remote = 'file://' + str(reuse) if reuse and (reuse / '.git').exists() else url
        latest.run(['git', '-c', 'http.version=HTTP/1.1', '-C', work, 'fetch', '--depth=1', remote,
                    pin + ':refs/heads/pinned'], args.out / 'bundle.log')
        bundle = args.out / (str(index) + '.bundle')
        latest.run(['git', '-C', work, 'bundle', 'create', bundle, 'refs/heads/pinned'], args.out / 'bundle.log')
        shallow = work / '.git/shallow'
        rows.append({'path': relative, 'commit': pin, 'url': url, 'bundle': bundle.name,
                     'sha256': latest.digest(bundle), 'shallow': shallow.read_text() if shallow.exists() else ''})
    wheelhouse = args.out / 'wheels'
    wheelhouse.mkdir(exist_ok=True)
    latest.run([sys.executable, '-m', 'pip', 'download', '--only-binary=:all:', '--platform', 'manylinux2014_aarch64',
        '--implementation', 'cp', '--python-version', args.python_version, '--abi', 'cp' + args.python_version,
        '-r', ROOT / 'tmac_experiment/python-requirements.txt', '-c', ROOT / 'tmac_experiment/python-constraints.txt',
        'setuptools<76', 'wheel<1', 'pip<25', '--dest', wheelhouse], args.out / 'bundle.log')
    llvm = None
    if args.llvm_archive:
        llvm = args.out / LLVM_NAME
        shutil.copy2(args.llvm_archive, llvm)
    elif args.download_llvm:
        llvm = args.out / LLVM_NAME
        latest.run(['curl', '--fail', '-L', '--retry', '3', '--connect-timeout', '20', '--output', llvm,
            'https://github.com/llvm/llvm-project/releases/download/llvmorg-17.0.6/' + LLVM_NAME], args.out / 'bundle.log')
    latest.write(manifest_path, {'schema': 1, 'source': config['source'], 'repositories': rows,
        'wheels': {path.name: latest.digest(path) for path in sorted(wheelhouse.glob('*.whl'))},
        'python_version': args.python_version, 'binary_platform': 'Linux AArch64, manylinux2014; no Mac binaries',
        'llvm': {'archive': LLVM_NAME, 'sha256': latest.digest(llvm)} if llvm else None,
        'llvm_requirement': 'reuse existing Linux AArch64 LLVM 17.0.6, or bundle --llvm-archive/--download-llvm'})
    with tarfile.open(args.out / 'tmac-dependencies.tar.gz', 'w:gz') as package:
        package.add(manifest_path, arcname='dependencies.json')
        package.add(wheelhouse, arcname='wheels')
        for row in rows:
            package.add(args.out / row['bundle'], arcname=row['bundle'])
        if llvm:
            package.add(llvm, arcname=LLVM_NAME)
    print(args.out / 'tmac-dependencies.tar.gz')


def restore_bundle(bundle, root, config):
    staging = root / 'offline'
    staging.mkdir(parents=True, exist_ok=True)
    with tarfile.open(bundle) as package:
        for entry in package.getmembers():
            path = Path(entry.name)
            if path.is_absolute() or '..' in path.parts or entry.issym() or entry.islnk() or not (entry.isfile() or entry.isdir()):
                raise ValueError('Unsafe dependency archive path: ' + entry.name)
        package.extractall(staging)
    manifest = json.loads((staging / 'dependencies.json').read_text())
    if manifest['source'] != config['source']:
        raise ValueError('Offline source pins differ from experiment config')
    current_python = str(sys.version_info.major) + str(sys.version_info.minor)
    if manifest['python_version'] != current_python:
        raise ValueError(f'Offline wheels require Python {manifest["python_version"]}; current Python is {current_python}')
    expected = {(relative, pin) for relative, pin, _ in repositories(config)}
    if {(row['path'], row['commit']) for row in manifest['repositories']} != expected:
        raise ValueError('Incomplete offline Git bundle set')
    for row in manifest['repositories']:
        archive = staging / row['bundle']
        if archive.parent != staging or latest.digest(archive) != row['sha256']:
            raise ValueError('Dependency bundle checksum mismatch')
        target = root / row['path']
        if target.exists() and (target / '.git').exists():
            if not experiment.git_has_commit(target, row['commit']):
                raise ValueError(f'Refusing to replace existing checkout: {target}')
            continue
        if target.exists() and any(target.iterdir()):
            raise ValueError(f'Refusing to overwrite nonempty source directory: {target}')
        target.mkdir(parents=True, exist_ok=True)
        latest.run(['git', 'init', target], root / 'restore.log')
        # A shallow bundle requires its boundary before unbundle traverses parents.
        if row['shallow']:
            (target / '.git/shallow').write_text(row['shallow'])
        latest.run(['git', '-C', target, 'bundle', 'unbundle', archive], root / 'restore.log')
        latest.run(['git', '-C', target, 'checkout', '--detach', row['commit']], root / 'restore.log')
        latest.run(['git', '-C', target, 'remote', 'add', 'origin', row['url']], root / 'restore.log')
    for name, checksum in manifest['wheels'].items():
        if Path(name).name != name or latest.digest(staging / 'wheels' / name) != checksum:
            raise ValueError('Wheel checksum mismatch')
    if manifest['llvm']:
        archive = staging / manifest['llvm']['archive']
        if archive.name != LLVM_NAME or latest.digest(archive) != manifest['llvm']['sha256']:
            raise ValueError('LLVM archive checksum mismatch')
        os.environ['TMAC_LLVM_ARCHIVE'] = str(archive)
    os.environ.update(PIP_NO_INDEX='1', PIP_FIND_LINKS=str(staging / 'wheels'))
    return manifest


def check(root, out, llvm_root=None):
    if platform.system() != 'Linux' or platform.machine() != 'aarch64':
        raise ValueError('Environment execution checks require a Linux AArch64 compute node')
    config = json.loads((ROOT / 'tmac_experiment/config.json').read_text())
    config['paths']['tmac_root'] = str(root)
    source = root / 'source'
    commits = experiment.verify_source(config, source)
    from kunpeng_tmac_retune import validate_generator
    validate_generator(source)
    env = os.environ.copy()
    env.update(experiment.source_environment(source, llvm_root, env))
    env.update(TVM_NUM_THREADS='1', TVM_BIND_THREADS='0')
    python = root / 'venv/bin/python'
    out.mkdir(parents=True, exist_ok=True)
    latest.run([python, '-m', 'pip', 'freeze', '--all'], out / 'check.log', env=env, output=out / 'python-packages.txt')
    latest.run([python, ROOT / 'tmac_experiment/scripts/smoke_autotvm.py', out, TARGET], out / 'check.log', env=env)
    latest.run(['lscpu'], out / 'check.log', output=out / 'lscpu.txt')
    latest.run(['numactl', '--hardware'], out / 'check.log', output=out / 'numa.txt')
    probe = out / 'sve.c'
    probe.write_text('#include <arm_sve.h>\n#include <stdio.h>\nint main(void) { printf("%llu\\n", (unsigned long long)svcntb()); return 0; }\n')
    latest.run(['gcc', '-O2', '-march=armv8.6-a+sve+dotprod+i8mm+fp16', probe, '-o', out / 'sve'], out / 'check.log')
    latest.run([out / 'sve'], out / 'check.log', output=out / 'sve-bytes.txt')
    report = {'status': 'environment_smoke_pass', 'source': commits, 'root': str(root),
              'llvm_root': env['TMAC_LLVM_ROOT'], 'python': str(python), 'tvm_library_path': env['TVM_LIBRARY_PATH'],
              'sve_bytes': int((out / 'sve-bytes.txt').read_text()), 'allowed_cpus': sorted(os.sched_getaffinity(0)),
              'tools': {name: subprocess.check_output([name, '--version'], env=env).decode(errors='replace').splitlines()[0]
                        for name in ('gcc', 'g++', 'clang', 'clang++', 'llvm-config', 'cmake', 'git')},
              'cgroup': Path('/proc/self/cgroup').read_text(), 'model_validation': 'not_run'}
    latest.write(out / 'environment.json', report)
    return report


def main():
    config = json.loads((ROOT / 'tmac_experiment/config.json').read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('check', 'prepare', 'bundle'))
    parser.add_argument('--root', type=Path, default=Path(config['paths']['tmac_root']))
    parser.add_argument('--build-root', type=Path, help='isolated destination if the existing environment fails its checks')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--source', type=Path, help='optional populated source tree to seed offline Git bundles')
    parser.add_argument('--offline-bundle', type=Path)
    parser.add_argument('--llvm-root', type=Path)
    parser.add_argument('--llvm-archive', type=Path)
    parser.add_argument('--download-llvm', action='store_true')
    parser.add_argument('--python-version', choices=('38', '39', '310', '311'), default='310')
    args = parser.parse_args()
    for key in ('root', 'build_root', 'out', 'source', 'offline_bundle', 'llvm_root', 'llvm_archive'):
        if getattr(args, key):
            setattr(args, key, getattr(args, key).resolve())
    if args.out.exists():
        parser.error('--out must be new; existing environment results are preserved')
    args.out.mkdir(parents=True)
    try:
        if args.action == 'bundle':
            dependency_bundle(args, config)
            return 0
        if platform.system() != 'Linux' or platform.machine() != 'aarch64':
            raise ValueError('Run check/prepare on a Linux AArch64 compute node; use bundle on Mac')
        try:
            report = check(args.root, args.out, args.llvm_root)
            print('Reused validated environment: ' + report['root'])
            return 0
        except Exception as error:
            latest.write(args.out / 'existing-check-failure.json', {'error': str(error)})
            if args.action == 'check':
                raise
        build_root = args.build_root or args.root / 'tuning-env-v1'
        if build_root.resolve() == args.root.resolve():
            raise ValueError('--build-root must differ from the existing root')
        build_root.mkdir(parents=True, exist_ok=True)
        if args.offline_bundle:
            restore_bundle(args.offline_bundle, build_root, config)
        if args.llvm_root:
            os.environ['TMAC_LLVM_ROOT'] = str(args.llvm_root)
        elif (args.root / 'setup-environment.json').is_file():
            os.environ['TMAC_LLVM_ROOT'] = json.loads((args.root / 'setup-environment.json').read_text())['llvm_root']
        if args.llvm_archive:
            os.environ['TMAC_LLVM_ARCHIVE'] = str(args.llvm_archive)
        if args.download_llvm and not args.offline_bundle:
            archive = build_root / LLVM_NAME
            if not archive.exists():
                latest.run(['curl', '--fail', '-L', '--retry', '3', '--output', archive,
                    'https://github.com/llvm/llvm-project/releases/download/llvmorg-17.0.6/' + LLVM_NAME], args.out / 'prepare.log')
            os.environ['TMAC_LLVM_ARCHIVE'] = str(archive)
        isolated = copy.deepcopy(config)
        isolated['paths']['tmac_root'] = str(build_root)
        experiment.setup(isolated, experiment.Recorder(args.out))
        report = check(build_root, args.out / 'prepared-check', args.llvm_root)
        latest.write(args.out / 'environment.json', report)
        print('Prepared isolated environment: ' + report['root'])
        return 0
    except Exception as error:
        latest.write(args.out / 'failure.json', {'error': str(error)})
        print('Failed: ' + str(error), file=sys.stderr)
        return 1
    finally:
        if args.action != 'bundle':
            with tarfile.open(args.out / 'environment-results.tar.gz', 'w:gz') as package:
                for path in args.out.rglob('*'):
                    if path.is_file() and path.suffix in ('.json', '.log', '.txt', '.c'):
                        package.add(path, arcname=str(path.relative_to(args.out)))
            print('Environment logs: ' + str(args.out / 'environment-results.tar.gz'))


if __name__ == '__main__':
    sys.exit(main())
