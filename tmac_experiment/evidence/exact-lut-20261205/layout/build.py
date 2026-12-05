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
header = (root/'lut-prep-screen/q8-lut.h').read_text()
old = '            const auto * a = packed + (g * channels + col) * 16;'
new = '            const auto * a = packed + ((col / 8) * (k / 32) + g) * 128;'
assert header.count(old) == 1
candidate = header.replace(old,new)
(out/'q8-lut.h').write_text(candidate)
(out/'layout-consumer.patch').write_text(''.join(difflib.unified_diff(header.splitlines(True),candidate.splitlines(True),'a/q8-lut.h','b/q8-lut.h')))
src = out/'q8-backend.cpp'
original = (root/'lut-prep-screen/q8-backend.cpp').read_text()
before = '    memset(weights, 0, m * k / 2);'
after = '    const bool panel_major = exact_lut(c);\n' + before
assert original.count(before)==1
changed = original.replace(before,after)
before = '                weights[out] |= nibble << (pair * 4);'
after = '''                const size_t panel_out = (((tile * (bm / (2 * si)) + block) * (kg / kf) + ki / kf) * kf + ki % kf) * si + input;
                weights[panel_major ? panel_out : out] |= nibble << (pair * 4);'''
assert changed.count(before)==1
changed=changed.replace(before,after)
src.write_text(changed)
(out/'layout-pack.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/q8-backend.cpp','b/q8-backend.cpp')))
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
    ('layout',build,[reference/'tuned-repack.o',obj]),
    ('prep',build,[reference/'tuned-repack.o',root/'lut-prep-screen/q8-backend.o']),
    ('native',small/'native-build',[reference/'native-repack.o']),
]:
    cmd = shlex.split((target_build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(root/'lut-captured-screen/check-captured.o')
    cmd[cmd.index('-o')+1]=str(out/f'{target}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,backend))
    run(cmd,target_build)
guard = out/'guard-input.cpp'
cmd = json.loads((numerics/'tile-guard-retry.log').read_text().splitlines()[0])
cmd = [str(guard) if a.endswith('/tile-guard.cpp') else str(out/'tile-guard') if a.endswith('/tile-guard') else a for a in cmd]
run(cmd,build)
