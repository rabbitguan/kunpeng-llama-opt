#!/usr/bin/env python3
"""Export pinned T-MAC templates with explicit, replayable schedule choices."""
import argparse
import configparser
import importlib.util
import json
import math
import os
import time
from pathlib import Path
import sys
from types import SimpleNamespace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--action', choices=('search', 'export'), default='export')
    parser.add_argument('--source', required=True, type=Path)
    parser.add_argument('--request', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    # Load only this source checkout, ahead of an editable installation.
    sys.path.insert(0, str(args.source / 'python'))
    import tvm
    from tvm import autotvm
    from tvm.autotvm.measure.measure_methods import default_module_loader
    from t_mac.ops import QGeMMLUTBitsCodegen
    from t_mac.ops.base import OpCodegen
    spec = importlib.util.spec_from_file_location('pinned_compile', args.source / 'deploy/compile.py')
    deploy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(deploy)
    shapes = request['shapes']
    if sorted(request['ns']) not in ([1], [1, 8]):
        raise ValueError('Only N=1 and optional N=8 are supported by this integration')
    if any(row['bm'] not in (128, 256, 512, 1024) or 4 * row['M'] % row['bm'] for row in shapes):
        raise ValueError('Invalid pinned Q4_0 schedule')

    class ExplicitSchedule(QGeMMLUTBitsCodegen):
        def _define_config(self, cfg, M, N, K):
            matches = [row for row in shapes if row['M'] * 4 == M and row['K'] == K]
            if len(matches) != 1:
                raise ValueError('Shape not in generation request')
            cfg.define_knob('bm', [matches[0]['bm']])
            cfg.define_knob('bn', [8])
            cfg.define_knob('kfactor', [8])
            OpCodegen._define_config(self, cfg)

    if args.action == 'search':
        args.out.mkdir(parents=True, exist_ok=True)
        summaries = []
        class SearchSchedule(QGeMMLUTBitsCodegen):
            def _define_config(self, cfg, M, N, K):
                cfg.define_knob('bm', [bm for bm in request['bms'] if M % bm == 0])
                cfg.define_knob('bn', [8])
                cfg.define_knob('kfactor', [8])
                OpCodegen._define_config(self, cfg)

        class ResumeGrid(autotvm.tuner.GridSearchTuner):
            def __init__(self, task, measured):
                super().__init__(task)
                self.todo = [i for i in range(self.space.range_length) if self.space.is_index_valid(i) and i not in measured]
            def has_next(self):
                return bool(self.todo)
            def next_batch(self, size):
                indices, self.todo = self.todo[:size], self.todo[size:]
                return [self.space.get(i) for i in indices]

        for row in shapes:
            for n in request['ns']:
                op = SearchSchedule(name='qgemm_lut', dtype='int8', target=request['target'], save_dir=str(args.out),
                    tune=False, verify=False, cc=request['clang'], cc_opts=request['clang_options'],
                    num_threads=request['tune_threads'], bits=4, group_size=32, act_group_size=32,
                    out_dtype='float16', aggregation_dtype='int32', fast_aggregation=False, zero_point=False)
                op._vectorization = False
                name = op.get_template_name(row['M'] * 4, n, row['K'])
                op.template(name)
                task = autotvm.task.create(name, args=(row['M'] * 4, n, row['K']), target=op.target)
                path = args.out / (name + '.autotvm.log')
                records = []
                if path.exists():
                    lines = path.read_text().splitlines()
                    valid_lines = []
                    for index, line in enumerate(lines):
                        try:
                            pair = autotvm.record.decode(line)
                        except Exception:
                            if index != len(lines) - 1:
                                raise ValueError('Corrupt tuning journal before its final line')
                            path.rename(str(path) + '.interrupted-' + str(time.time_ns()))
                            path.write_text(''.join(value + '\n' for value in valid_lines))
                            break
                        if pair[0].task.workload != task.workload or str(pair[0].target) != str(task.target):
                            raise ValueError('Tuning log workload/target mismatch')
                        valid_lines.append(line)
                        records.append(pair)
                measured = {inp.config.index for inp, _ in records}
                tuner = ResumeGrid(task, measured)
                def preload(remote, build_result):
                    remote.get_function('runtime.config_threadpool')(1, request['tune_threads'])
                    if remote.get_function('runtime.NumThreads')() != request['tune_threads']:
                        raise ValueError('TVM worker thread count differs from request')
                options = autotvm.measure_option(
                    builder=autotvm.LocalBuilder(timeout=120, n_parallel=1),
                    runner=autotvm.LocalRunner(timeout=120, number=10, repeat=2,
                        module_loader=default_module_loader(preload)))
                def checkpoint(tuner, inputs, results):
                    with path.open('a') as stream:
                        for inp, result in zip(inputs, results):
                            stream.write(autotvm.record.encode(inp, result) + '\n')
                            stream.flush()
                            os.fsync(stream.fileno())
                            records.append((inp, result))
                            print(name, inp.config, result, flush=True)
                remaining = max(0, min(request['trials'], len(task.config_space)) - len(measured))
                if remaining:
                    tuner.tune(n_trial=remaining, measure_option=options, callbacks=[checkpoint])
                candidates = []
                for inp, result in records:
                    costs = [float(x) for x in result.costs] if result.error_no == 0 else []
                    candidates.append({'config': inp.config.to_json_dict(), 'bm': inp.config['bm'].val,
                        'bn': inp.config['bn'].val, 'kfactor': inp.config['kfactor'].val,
                        'costs_s': costs, 'error_no': int(result.error_no),
                        'mean_s': sum(costs) / len(costs) if costs else None})
                valid = [value for value in candidates if value['error_no'] == 0 and value['costs_s'] and
                         all(math.isfinite(x) and x > 0 for x in value['costs_s'])]
                summaries.append({'K': row['K'], 'M': row['M'], 'N': n, 'name': name,
                    'search_space': str(task.config_space), 'space_size': len(task.config_space),
                    'trials_requested': request['trials'], 'records': candidates,
                    'ranking': sorted(valid, key=lambda value: value['mean_s']),
                    'status': 'pass' if valid else 'failed', 'raw_log': path.name})
                (args.out / 'summary.json').write_text(json.dumps(summaries, indent=2) + '\n')
        (args.out / 'search-manifest.json').write_text(json.dumps({'status': 'measured', 'request': request,
            'tvm': tvm.__version__, 'tvm_module': tvm.__file__, 'tuning_cache_policy': 'one fixed allocation per timed candidate; hot weights',
            'thread_binding': 'numactl inherited, TVM_BIND_THREADS=0',
            'measure_protocol': 'one warmup, number=10, repeat=2; repeat<=2 avoids the pinned runner removing extrema',
            'budget_fix': 'direct bounded GridSearchTuner; bypass OpCodegen.tuning hard-coded 1000',
            'resume_fix': 'GridSearchTuner.load_history is a no-op in pinned TVM; skip recorded configuration indices explicitly'}, indent=2) + '\n')
        if not any(row['status'] == 'pass' for row in summaries):
            raise ValueError('No AutoTVM measurement succeeded; inspect raw logs')
        return

    deploy.QGeMMLUTBitsCodegen = ExplicitSchedule
    deploy.extract_kernel_shapes = lambda *_: [[4, row['M'], row['K'], n, -1] for row in shapes for n in request['ns']]
    deploy.FLAGS = SimpleNamespace(out_path=str(args.out), tune=False, reuse_tuned=False, one_thread_block=True,
                                  num_threads=1, gen_c_code=True, act_group_size=32, group_size=32,
                                  preset_model='llama-3-8b-4bit', model_dir=None, zero_point=False,
                                  fast_aggregation=False, thread_affinity=1, disable_assert=True)
    args.out.mkdir(parents=True, exist_ok=True)
    deploy.compile(target=request['target'], cc=request['clang'], cc_opts=request['clang_options'],
                   eval_kwargs={}, out_dtype='float16', aggregation_dtype='int32')
    cfg = configparser.ConfigParser()
    cfg.read(args.out / 'kcfg.ini')
    for section in cfg.sections():
        cfg[section]['bn'] = '8'
    with (args.out / 'kcfg.ini').open('w') as stream:
        cfg.write(stream)
    (args.out / 'generator.json').write_text(json.dumps({'status': 'exported_not_validated', 'tvm': tvm.__version__,
        'tvm_module': tvm.__file__, 'tmac_source': str(args.source), 'request': request,
        'search_timing': 'external deployment compiler and GGML graph, not LLVM evaluator',
        'tvm_runtime_threads': 1, 'generated_consumer_threads': 1}, indent=2) + '\n')


if __name__ == '__main__':
    main()
