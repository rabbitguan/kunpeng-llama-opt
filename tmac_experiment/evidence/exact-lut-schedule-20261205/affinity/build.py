import json
from pathlib import Path
import shlex
import subprocess

out = Path(__file__).resolve().parent
root = out.parent
small = root/'small'
n = root/'numerics-4x4'
tuned = small/'tuned-build'
entries = json.loads((tuned/'compile_commands.json').read_text())
entry = next(e for e in entries if e.get('output') == 'CMakeFiles/tmac-latest-check.dir/check.cpp.o')
src = (root/'lut-captured-screen/check-captured.cpp').read_text()
line = '                auto pool_params = ggml_threadpool_params_default(threads);'
assert src.count(line)==1
src = src.replace(line,line+'''
                pool_params.strict_cpu = true;
                for (int worker = 0; worker < threads; ++worker) {
                    pool_params.cpumask[128 + 2 * worker] = true;
                }''')
source=out/'check-captured.cpp'
source.write_text(src)
obj=out/'check-captured.o'
def run(cmd,cwd):
    print(json.dumps({'cwd':str(cwd),'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)
cmd=shlex.split(entry['command'])
cmd[cmd.index('-o')+1]=str(obj)
cmd[-1]=str(source)
run(cmd,entry['directory'])
for name, build, override in [
    ('native',small/'native-build',[n/'native-repack.o']),
    ('candidate',tuned,[n/'tuned-repack.o',root/'lut-workers-screen/q8-backend.o']),
]:
    cmd=shlex.split((build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(obj)
    cmd[cmd.index('-o')+1]=str(out/f'{name}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,override))
    run(cmd,build)
