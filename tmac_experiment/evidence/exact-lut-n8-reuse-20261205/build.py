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
import hashlib
base = root/'lut-workers-screen'
original = (base/'q8-lut.h').read_text()
changed = (out/'reuse.h').read_text()
(out/'q8-lut.h').write_text(changed)
(out/'reuse-kernel.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/q8-lut.h','b/q8-lut.h')))
src = out/'q8-backend.cpp'
backend = (base/'q8-backend.cpp').read_text()
a = backend.index('            static const bool contiguous')
b = backend.index('            if (params->ith == 0',a)
old = backend[a:b]
new = '''            static const bool reuse = std::getenv("TMAC_EXACT_N8_REUSE") != nullptr;
            const int full_rows = reuse ? rows / 8 * 8 : 0;
            const int64_t batches = int64_t(full_rows / 8) * c.n_tile_num;
            for (int64_t task = params->ith; task < batches; task += params->nth) {
                const size_t first = task / c.n_tile_num * 8, tile = task % c.n_tile_num;
                const q8_lut::group * tables[8];
                float * outputs[8];
                for (int i = 0; i < 8; ++i) {
                    tables[i] = reinterpret_cast<const q8_lut::group *>(workspace + (first+i) * rw);
                    outputs[i] = reinterpret_cast<float *>(static_cast<uint8_t *>(op->data) + (first+i) * op->nb[1]) + tile * channels;
                }
                q8_lut::tile8(k, channels, weights + tile * (channels / 8) * (k / 32) * 144, tables, outputs);
            }
'''
old = old.replace('int64_t(rows) * c.n_tile_num','int64_t(rows - full_rows) * c.n_tile_num')
old = old.replace('const size_t row = task / c.n_tile_num,','const size_t row = full_rows + task / c.n_tile_num,')
changed_backend = backend[:a]+new+old+backend[b:]
changed_backend = changed_backend.replace('rows=%d threads=%d kernel_N=1 consumer=q8_lut', 'rows=%d threads=%d kernel_N=%d consumer=q8_lut').replace('weight->name, rows, params->nth);','weight->name, rows, params->nth, full_rows ? 8 : 1);',1)
src.write_text(changed_backend)
(out/'reuse-dispatch.patch').write_text(''.join(difflib.unified_diff(backend.splitlines(True),changed_backend.splitlines(True),'a/q8-backend.cpp','b/q8-backend.cpp')))
capture = (root/'lut-captured-screen/check-captured.cpp').read_text()
a = capture.index('            const char * activation_path')
b = capture.index('            for (int row = 0; row < rows;',a)
capture = capture[:a]+'''            const char * activation_path = std::getenv("SCREEN_ACTIVATION");
            require(activation_path, "expected captured activations");
            std::vector<float> six(6 * size_t(k));
            std::ifstream activation(activation_path, std::ios::binary);
            activation.read(reinterpret_cast<char *>(six.data()), six.size() * sizeof(float));
            require(activation.good() && activation.peek() == EOF, "activation size mismatch");
            for (int row = 0; row < rows; ++row) {
                std::copy_n(six.data() + (row % 6) * k, k, input.data() + row * k);
            }
'''+capture[b:]
capture = capture.replace('if (stream_weights && rows != 1 && (!multirow_checks || rows != 8)) continue;', 'if (stream_weights && rows != 8) continue;')
check_src = out/'check.cpp'
check_src.write_text(capture)
check = next(e for e in json.loads((build/'compile_commands.json').read_text()) if e.get('output') == 'CMakeFiles/tmac-latest-check.dir/check.cpp.o')
check_obj = out/'check.o'
obj = out/'q8-backend.o'
entry = next(e for e in json.loads((build/'compile_commands.json').read_text()) if e['file'].endswith('/tuned-backend.cpp'))
cmd = shlex.split(entry['command'])
cmd[cmd.index('-o')+1] = str(obj)
cmd[-1] = str(src)

def run(cmd,cwd):
    print(json.dumps({'cwd':str(cwd),'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)

run(cmd,entry['directory'])
cmd = shlex.split(check['command'])
cmd[cmd.index('-o')+1] = str(check_obj)
cmd[-1] = str(check_src)
run(cmd,check['directory'])
for name, target, backend in [
    ('reuse',build,[reference/'tuned-repack.o',obj]),
    ('legacy',small/'tuned_n8-build',[reference/'tuned-repack.o']),
    ('native',small/'native-build',[reference/'native-repack.o']),
]:
    cmd = shlex.split((target/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')] = str(check_obj)
    cmd[cmd.index('-o')+1]=str(out/(name+'-captured'))
    idx = cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx] = list(map(str,backend))
    run(cmd,target)
