import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

out = Path(__file__).resolve().parent
reference = out.parent/'numerics-4x4'
sys.path.insert(0, str(out.parents[2]/'tools'))
from kunpeng_tmac_retune import STAGES, compare_validation

profile = json.loads((out.parent/'small/manifest.json').read_text())['identity']['profile']
env = os.environ.copy()
for key,value in profile['toolchain']['env'].items():
    if value is None:
        env.pop(key,None)
    else:
        env[key]=value
for key in ('GOMP_CPU_AFFINITY','KMP_AFFINITY','OMP_PLACES','TMAC_Q8_LUT','TMAC_TRACE_DISPATCH'):
    env.pop(key,None)
env.update(OMP_NUM_THREADS='32', OMP_DYNAMIC='FALSE', OMP_PROC_BIND='FALSE', GGML_FUSED_CPP_SDPA='1')
bind = ['numactl', '--physcpubind='+','.join(map(str,profile['cpus'][:32])), '--membind=2']
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def run(tag, program, args, output=None):
    cmd = bind + [str(program)] + list(map(str,args))
    record = {'command':cmd,'sha256':digest(program)}
    print(tag,flush=True)
    with (out/'model-commands.jsonl').open('a') as log:
        log.write(json.dumps(record)+'\n')
    with (out/(tag+'.log')).open('x') as log:
        if output is None:
            subprocess.run(cmd, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
        else:
            with output.open('x') as data:
                subprocess.run(cmd, env=env, stdout=data, stderr=log, check=True)

for flash in ('off','on'):
    gate = json.loads((out/f'gate-{flash}.json').read_text())
    assert len(gate['steps']) == 19 and all(row['status']=='pass' for row in gate['steps'])
for i in range(3):
    for depth in (0,1024):
        for variant in (('native','quant') if i%2==0 else ('quant','native')):
            tag = f'confirm-r{i}-d{depth}-{variant}'
            program = reference/'native-bench' if variant=='native' else out/'quant-bench'
            run(tag,program,['-m',profile['model'],'-ngl',0,'-fa','on','-ctk','f16','-ctv','f16',
                '-b',512,'-ub',512,'-t',32,'-p',0,'-n',128,'-d',depth,'-r',1,'-o','json'],out/(tag+'.json'))
