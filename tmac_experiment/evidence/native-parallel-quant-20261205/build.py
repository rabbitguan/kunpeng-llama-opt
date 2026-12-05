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
marker = '        // INFO: Quantization is done in planes'
begin = original.index(marker, begin)
end = original.index('        // disable for NUMA', begin)
parallel = '''        if (NB_COLS == 4 && INTER_SIZE == 4 && PARAM_TYPE == GGML_TYPE_Q8_0 &&
                src0->type == GGML_TYPE_Q4_0 && ne10 == 14336 && ne01 == 4096 && ne11 == 1 && ne12 == 1) {
            const int workers = std::min(nth, 4);
            if (ith < workers) {
                const int64_t blocks = ne10 / QK8_0;
                const int64_t first = blocks * ith / workers;
                const int64_t last = blocks * (ith + 1) / workers;
                from_float(static_cast<const float *>(src1->data) + first * QK8_0,
                           wdata + first * sizeof(block_q8_0), (last - first) * QK8_0);
            }
        } else {
'''
body = ''.join('    ' + line if line.strip() else line for line in original[begin:end].rstrip().splitlines(keepends=True))
changed = original[:begin] + parallel + body + '\n        }\n\n' + original[end:]
candidate = out / 'quant-repack.cpp'
candidate.write_text(changed)
(out/'quant.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True), changed.splitlines(True), 'a/'+relative, 'b/'+relative)))
entry = next(row for row in json.loads((build/'compile_commands.json').read_text()) if row['file'].endswith('/ggml-cpu/repack.cpp'))
obj = out/'quant-repack.o'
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
cmd[cmd.index('-o')+1] = str(out/'quant-operator')
idx = next(i for i,a in enumerate(cmd) if a.endswith('/libggml-cpu.a'))
cmd[idx:idx] = [str(obj)]
run(cmd, build)
