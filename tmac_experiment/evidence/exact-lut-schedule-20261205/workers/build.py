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
(out/'q8-lut.h').write_bytes((root/'lut-schedule-screen/q8-lut.h').read_bytes())
src = out/'q8-backend.cpp'
original = (root/'lut-schedule-screen/q8-backend.cpp').read_text()
line = '                const int workers = std::min(params->nth, 8);'
assert original.count(line)==1
replacement = '''                static const int limit = [] {
                    const char * value = std::getenv("TMAC_EXACT_PREP_WORKERS");
                    if (!value) {
                        return 8;
                    }
                    const int requested = std::atoi(value);
                    return requested == 4 || requested == 16 || requested == 32 ? requested : 8;
                }();
                const int workers = std::min(params->nth, limit);'''
changed = original.replace(line,replacement)
src.write_text(changed)
(out/'workers.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/q8-backend.cpp','b/q8-backend.cpp')))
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
    ('workers',build,[reference/'tuned-repack.o',obj]),
    ('native',small/'native-build',[reference/'native-repack.o']),
]:
    cmd = shlex.split((target_build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(root/'lut-captured-screen/check-captured.o')
    cmd[cmd.index('-o')+1]=str(out/f'{target}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,backend))
    run(cmd,target_build)
