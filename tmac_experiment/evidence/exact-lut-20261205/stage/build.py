import json
from pathlib import Path
import shlex
import subprocess

out = Path(__file__).resolve().parent
root = out.parent
build = root/'small/tuned-build'
entry = next(e for e in json.loads((build/'compile_commands.json').read_text()) if e['file'].endswith('/tuned-backend.cpp'))
def run(cmd,cwd):
    print(json.dumps({'cwd':str(cwd),'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)
for mode, folder in [('exact',root/'numerics'),('prep',root/'lut-prep-screen')]:
    src=(folder/'q8-backend.cpp').read_text()
    a=src.index('        if (exact_lut(c))',src.index('        auto * local = workspace'))
    b=src.index('        auto * input = reinterpret_cast<half *>(local);',a)
    body=src[a:b]
    body=body.replace('        if (exact_lut(c)) {','        if (exact_lut(c)) {\n            const auto start = stage::now();',1)
    body=body.replace('            ggml_barrier(params->threadpool);','''            const auto barrier = stage::now();
            ggml_barrier(params->threadpool);
            const auto compute = stage::now();
            long tiles = 0;''')
    body=body.replace('                q8_lut::tile','                ++tiles;\n                q8_lut::tile')
    body=body.replace('            if (params->ith == 0', '''            const auto end = stage::now();
            stage::save(params->ith, {0, stage::us(start,barrier), stage::us(barrier,compute),
                stage::us(compute,end), 0, rows, tiles});
            if (params->ith == 0''')
    source=out/f'{mode}-profile.cpp'
    source.write_text('#include "stages.h"\n'+src[:a]+body+src[b:])
    obj=out/f'{mode}-profile.o'
    cmd=shlex.split(entry['command'])
    cmd[cmd.index('-o')+1]=str(obj)
    cmd[1:1]=['-iquote',str(folder)]
    cmd[-1]=str(source)
    run(cmd,entry['directory'])
    cmd=shlex.split((build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(root/'lut-captured-screen/check-captured.o')
    cmd[cmd.index('-o')+1]=str(out/f'{mode}-profile')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=[str(root/'numerics-4x4/tuned-repack.o'),str(obj)]
    run(cmd,build)
