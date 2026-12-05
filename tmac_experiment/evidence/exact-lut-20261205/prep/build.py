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
header = (root/'lut-single-screen/q8-lut.h').read_text()
(out/'q8-lut.h').write_text(header)
original = (numerics/'q8-backend.cpp').read_text()
start = original.index('            for (int row = params->ith; row < rows; row += params->nth)', original.index('        auto * local = workspace'))
end = original.index('            ggml_barrier',start)
partition = """            if (rows == 1) {
                const int workers = std::min(params->nth, 8);
                if (params->ith < workers) {
                    const int groups = k / 32;
                    const int first = groups * params->ith / workers;
                    const int last = groups * (params->ith + 1) / workers;
                    if (first < last) {
                        const auto * x = static_cast<const float *>(activation->data);
                        q8_lut::prepare((last - first) * 32, x + first * 32,
                                        reinterpret_cast<block_q8_0 *>(local),
                                        reinterpret_cast<q8_lut::group *>(workspace) + first);
                    }
                }
            } else {
"""
previous = ''.join('    '+line for line in original[start:end].splitlines(keepends=True))
changed = original[:start] + partition + previous + '            }\n' + original[end:]
(out/'prep.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/q8-backend.cpp','b/q8-backend.cpp')))
src = out/'q8-backend.cpp'
src.write_text(changed)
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
    ('prep',build,[reference/'tuned-repack.o',obj]),
    ('single',build,[reference/'tuned-repack.o',root/'lut-single-screen/q8-backend.o']),
    ('native',small/'native-build',[reference/'native-repack.o']),
]:
    cmd = shlex.split((target_build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(root/'lut-captured-screen/check-captured.o')
    cmd[cmd.index('-o')+1]=str(out/f'{target}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,backend))
    run(cmd,target_build)
