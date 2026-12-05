import json
from pathlib import Path
import subprocess

p = Path(__file__).resolve().parent
entries=[]
for line in (p/'build.log').read_text().splitlines():
    if line.startswith('{"cwd"'):
        entries.append(json.loads(line))
compiler=next(e for e in entries if e['command'][-1].endswith('/q8-backend.cpp'))
linker=next(e for e in entries if str(p/'reuse-captured') in e['command'])
source=(p/'q8-backend.cpp').read_text()
a=source.index('        if (exact_lut(c))',source.index('        auto * local = workspace'))
b=source.index('        auto * input = reinterpret_cast<half *>(local);',a)
body=source[a:b]
body=body.replace('        if (exact_lut(c)) {','        if (exact_lut(c)) {\n            const auto start = stage::now();',1)
body=body.replace('            ggml_barrier(params->threadpool);','''            const auto barrier = stage::now();
            ggml_barrier(params->threadpool);
            const auto begin_consume = stage::now();''')
body=body.replace('            if (params->ith == 0', '''            const auto end_consume = stage::now();
            stage::save(params->ith,{0,stage::us(start,barrier),stage::us(barrier,begin_consume),
                stage::us(begin_consume,end_consume),0,rows,0});
            if (params->ith == 0''')
cpp=p/'profile.cpp'
cpp.write_text('#include "stages.h"\n'+source[:a]+body+source[b:])
for entry in (compiler, linker):
    cmd=[arg.replace(str(p/'q8-backend.o'),str(p/'profile.o')).replace(str(p/'reuse-captured'),str(p/'profile-captured')).replace(str(p/'q8-backend.cpp'),str(cpp)) for arg in entry['command']]
    print(json.dumps({'cwd':entry['cwd'],'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=entry['cwd'],check=True)
