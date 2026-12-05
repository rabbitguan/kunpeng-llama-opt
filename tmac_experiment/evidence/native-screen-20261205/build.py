import difflib
import json
from pathlib import Path
import shlex
import subprocess

out = Path(__file__).resolve().parent
root = out.parent
build = root / 'small/native-build'
relative = 'ggml/src/ggml-cpu/repack.cpp'
source = root / 'numerics-4x4/native-source' / relative
original = source.read_text()
begin = original.index('    void forward_mul_mat(ggml_compute_params * params')
marker = '        // disable for NUMA\n'
insert = original.index(marker, begin)
assert insert < original.index('    void forward_mul_mat_id(', begin)
changed = original[:insert] + '''        if (NB_COLS == 4 && INTER_SIZE == 4 && PARAM_TYPE == GGML_TYPE_Q8_0 &&
                src0->type == GGML_TYPE_Q4_0 && ne10 == 14336 && ne01 == 4096 && ne11 == 1 && ne12 == 1) {
            const int64_t panels = ne01 / NB_COLS;
            const int64_t first = (panels * ith / nth) * NB_COLS;
            const int64_t last = (panels * (ith + 1) / nth) * NB_COLS;
            ggml_barrier(params->threadpool);
            if (first < last) {
                forward_mul_mat_one_chunk(params, dst, first, last, 0, 1);
            }
            return;
        }

''' + original[insert:]
candidate = out / 'static-repack.cpp'
candidate.write_text(changed)
(out/'static.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True), 'a/'+relative, 'b/'+relative)))
entry = next(row for row in json.loads((build/'compile_commands.json').read_text()) if row['file'].endswith('/ggml-cpu/repack.cpp'))
obj = out/'static-repack.o'
cmd = shlex.split(entry['command'])
cmd[1:1] = ['-iquote', str(Path(entry['file']).parent)]
cmd[cmd.index('-o')+1] = str(obj)
cmd[cmd.index(entry['file'])] = str(candidate)
def run(cmd, cwd):
    print(json.dumps({'command': cmd, 'cwd': str(cwd)}), flush=True)
    subprocess.run(cmd, cwd=cwd, check=True)
run(cmd, entry['directory'])
target = 'tmac-latest-check'
link = build/'CMakeFiles'/f'{target}.dir/link.txt'
cmd = shlex.split(link.read_text())
cmd[cmd.index('-o')+1] = str(out/'static-operator')
idx = next(i for i,a in enumerate(cmd) if a.endswith('/libggml-cpu.a'))
cmd[idx:idx] = [str(obj)]
run(cmd, build)
