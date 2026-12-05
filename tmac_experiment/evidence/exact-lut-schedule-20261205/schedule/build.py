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
(out/'q8-lut.h').write_bytes((root/'lut-scale-screen/q8-lut.h').read_bytes())
src = out/'q8-backend.cpp'
original = (root/'lut-scale-screen/q8-backend.cpp').read_text()
line = '            for (int64_t task = params->ith; task < int64_t(rows) * c.n_tile_num; task += params->nth) {'
assert original.count(line)==2
replacement = '''            static const bool contiguous = std::getenv("TMAC_EXACT_CONTIGUOUS") != nullptr;
            const int64_t tasks = int64_t(rows) * c.n_tile_num;
            const bool use_contiguous = contiguous && rows == 1;
            const int64_t begin = use_contiguous ? tasks * params->ith / params->nth : params->ith;
            const int64_t end = use_contiguous ? tasks * (params->ith + 1) / params->nth : tasks;
            const int step = use_contiguous ? 1 : params->nth;
            for (int64_t task = begin; task < end; task += step) {'''
changed = original.replace(line,replacement,1)
src.write_text(changed)
(out/'schedule.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/q8-backend.cpp','b/q8-backend.cpp')))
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
    ('schedule',build,[reference/'tuned-repack.o',obj]),
    ('native',small/'native-build',[reference/'native-repack.o']),
]:
    cmd = shlex.split((target_build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(root/'lut-captured-screen/check-captured.o')
    cmd[cmd.index('-o')+1]=str(out/f'{target}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,backend))
    run(cmd,target_build)
