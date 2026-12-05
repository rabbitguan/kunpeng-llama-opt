import difflib
import json
from pathlib import Path
import shlex
import subprocess

out = Path(__file__).resolve().parent
root = out.parent
numerics = root/'numerics'
small = root/'small'
build = small/'tuned-build'
reference = root/'numerics-4x4'
original = (root/'lut-workers-screen/q8-lut.h').read_text()
changed = (out/'kblock.h').read_text()
(out/'q8-lut.h').write_text(changed)
(out/'kblock-consumer.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/q8-lut.h','b/q8-lut.h')))
src = out/'q8-backend.cpp'
backend = (root/'lut-workers-screen/q8-backend.cpp').read_text()
line = '                    auto * packed = weights + ((tile * (channels / 8) + panel) * groups + g) * 144;'
assert backend.count(line)==1
changed_backend = backend.replace(line,'''                    const size_t first = g / 32 * 32;
                    const size_t count = std::min(size_t(32), groups - first);
                    const size_t offset = (tile * groups + first) * (channels / 8) + panel * count + g - first;
                    auto * packed = weights + offset * 144;''')
src.write_text(changed_backend)
(out/'kblock-pack.patch').write_text(''.join(difflib.unified_diff(backend.splitlines(True),changed_backend.splitlines(True),'a/q8-backend.cpp','b/q8-backend.cpp')))
obj = out/'q8-backend.o'
entry = next(e for e in json.loads((build/'compile_commands.json').read_text()) if e['file'].endswith('/tuned-backend.cpp'))
cmd = shlex.split(entry['command'])
cmd[cmd.index('-o')+1] = str(obj)
cmd[-1] = str(src)

def run(cmd,cwd):
    print(json.dumps({'cwd':str(cwd),'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)

run(cmd,entry['directory'])
for target, target_build, backend in [
    ('kblock',build,[reference/'tuned-repack.o',obj]),
    ('native',small/'native-build',[reference/'native-repack.o']),
]:
    cmd = shlex.split((target_build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(root/'lut-captured-screen/check-captured.o')
    cmd[cmd.index('-o')+1]=str(out/f'{target}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,backend))
    run(cmd,target_build)

guard = out/'guard-input.cpp'
cmd = json.loads((root/'numerics/tile-guard-retry.log').read_text().splitlines()[0])
cmd = [str(guard) if a.endswith('/tile-guard.cpp') else str(out/'tile-guard') if a.endswith('/tile-guard') else a for a in cmd]
run(cmd,build)
