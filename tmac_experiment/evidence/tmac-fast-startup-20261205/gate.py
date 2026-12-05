import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

out = Path(__file__).resolve().parent
p=out.parent
sys.path.insert(0,str(out.parents[2]/'tools'))
from kunpeng_tmac_retune import STAGES, compare_validation

profile=json.loads((p/'small/manifest.json').read_text())['identity']['profile']
env=os.environ.copy()
for key,value in profile['toolchain']['env'].items():
    if value is None:
        env.pop(key,None)
    else:
        env[key]=value
for key in ('GOMP_CPU_AFFINITY','KMP_AFFINITY','OMP_PLACES'):
    env.pop(key,None)
env.update(OMP_NUM_THREADS='32',OMP_DYNAMIC='FALSE',OMP_PROC_BIND='FALSE',GGML_FUSED_CPP_SDPA='1',
           TMAC_Q8_LUT='1',TMAC_TRACE_PACK='1',TMAC_KCFG_FILE=str(p/'small/search_bm256-prefix/lib/kcfg.ini'))
bind=['numactl','--physcpubind='+','.join(map(str,profile['cpus'][:32])),'--membind=2']
def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
for flash in ('off','on'):
    stem=out/f'fast-gate-{flash}'
    binary=out/'fast-logits'
    dump=stem.with_suffix('.bin')
    command=bind+[str(binary),profile['model'],str(dump),'--validation',flash,'32']
    identity={'command':command,'binary_sha256':digest(binary),'config_sha256':digest(Path(env['TMAC_KCFG_FILE']))}
    print(json.dumps(identity),flush=True)
    with stem.with_suffix('.log').open('x') as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=90)
    log=stem.with_suffix('.log').read_text(errors='replace')
    assert log.count('tmac: packed tensor=') >= 221 and 'consumer=q8_lut' in log
    ref=p/f'numerics-4x4/native-{flash}.bin'
    rows=compare_validation(ref,dump,(ref.stat().st_size-8)//(4*len(STAGES)))
    result={'flash':flash,'sha256':digest(dump),'reference_sha256':digest(ref),'steps':rows,
            'packed_tensor_count':log.count('tmac: packed tensor='),'identity':identity}
    stem.with_suffix('.json').write_text(json.dumps(result,indent=2)+'\n')
    if len(rows)!=19 or any(row['status']!='pass' for row in rows):
        sys.exit('model gate failed')
    print(flash,'peak_nmse',max(row['nmse'] for row in rows),'identical',result['sha256']==result['reference_sha256'],flush=True)
