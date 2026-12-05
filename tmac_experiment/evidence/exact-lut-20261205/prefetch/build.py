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
header = (root/'lut-scale-screen/q8-lut.h').read_text()
start = header.index('            int16x8_t l[4]')
addition = '''            if (g + 8 < k / 32) {
                const auto * next = a + 8 * 144;
                __builtin_prefetch(next, 0, 1);
                __builtin_prefetch(next + 64, 0, 1);
                __builtin_prefetch(next + 128, 0, 1);
            }
'''
candidate = header[:start] + addition + header[start:]
(out/'q8-lut.h').write_text(candidate)
(out/'prefetch.patch').write_text(''.join(difflib.unified_diff(header.splitlines(True),candidate.splitlines(True),'a/q8-lut.h','b/q8-lut.h')))
src = out/'q8-backend.cpp'
src.write_bytes((root/'lut-scale-screen/q8-backend.cpp').read_bytes())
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
    ('prefetch',build,[reference/'tuned-repack.o',obj]),
    ('scale',build,[reference/'tuned-repack.o',root/'lut-scale-screen/q8-backend.o']),
    ('native',small/'native-build',[reference/'native-repack.o']),
]:
    cmd = shlex.split((target_build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(root/'lut-captured-screen/check-captured.o')
    cmd[cmd.index('-o')+1]=str(out/f'{target}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,backend))
    run(cmd,target_build)
