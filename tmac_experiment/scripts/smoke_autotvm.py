#!/usr/bin/env python3
"""Execute an LLVM operator and one real AutoTVM measurement on this host."""
import json
from pathlib import Path
import sys

import numpy as np
import tvm
from tvm import autotvm, te


@autotvm.template('kunpeng_retune_smoke')
def template(size):
    cfg = autotvm.get_config()
    cfg.define_knob('unroll', [1, 4])
    a = te.placeholder((size,), dtype='float32', name='a')
    b = te.compute((size,), lambda i: a[i] + tvm.tir.const(1, 'float32'), name='b')
    schedule = te.create_schedule(b.op)
    _, inner = schedule[b].split(b.op.axis[0], factor=cfg['unroll'].val)
    schedule[b].unroll(inner)
    return schedule, [a, b]


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    target = sys.argv[2]
    task = autotvm.task.create('kunpeng_retune_smoke', args=(256,), target=target)
    tuner = autotvm.tuner.GridSearchTuner(task)
    tuner.tune(n_trial=1, measure_option=autotvm.measure_option(
        builder=autotvm.LocalBuilder(timeout=120, n_parallel=1),
        runner=autotvm.LocalRunner(timeout=120, number=1, repeat=1)),
        callbacks=[autotvm.callback.log_to_file(str(out / 'smoke.autotvm.log'))])
    if tuner.best_measure_pair is None or tuner.best_measure_pair[1].error_no:
        raise RuntimeError('AutoTVM could not compile and execute its candidate')
    with autotvm.apply_history_best(str(out / 'smoke.autotvm.log')):
        with tvm.target.Target(target):
            schedule, tensors = template(256)
            module = tvm.build(schedule, tensors, target=target)
    source = np.arange(256, dtype='float32')
    result = tvm.nd.empty((256,), 'float32')
    module(tvm.nd.array(source), result)
    np.testing.assert_array_equal(result.numpy(), source + 1)
    (out / 'smoke.json').write_text(json.dumps({'status': 'pass', 'tvm': tvm.__version__,
        'target': target, 'costs_s': [float(x) for x in tuner.best_measure_pair[1].costs],
        'meaning': 'actual local LLVM build, AArch64 execution and one AutoTVM measurement; not model validation'}, indent=2) + '\n')


if __name__ == '__main__':
    main()
