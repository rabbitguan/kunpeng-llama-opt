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
src = Path(entry['file']).read_text().replace('#include "ggml.h"', '#include "ggml.h"\n#include "gguf.h"')
a=src.index('        std::mt19937 random(')
b=src.index('        const auto setup_start',a)
src=src[:a]+'''        const char * model_path = std::getenv("SCREEN_GGUF");
        const char * weight_name = std::getenv("SCREEN_WEIGHT");
        require(model_path && weight_name, "expected GGUF and tensor");
        ggml_context * metadata = nullptr;
        std::unique_ptr<gguf_context, decltype(&gguf_free)> gguf(gguf_init_from_file(model_path, {true, &metadata}), gguf_free);
        std::unique_ptr<ggml_context, decltype(&ggml_free)> meta(metadata, ggml_free);
        require(gguf && meta, "cannot open GGUF");
        const auto * tensor = ggml_get_tensor(meta.get(), weight_name);
        const int64_t id = gguf_find_tensor(gguf.get(), weight_name);
        require(id >= 0 && tensor && tensor->type == GGML_TYPE_Q4_0 &&
            tensor->ne[0] == k && tensor->ne[1] == m && ggml_nbytes(tensor) == raw.size(), "GGUF tensor mismatch");
        std::ifstream model(model_path, std::ios::binary);
        model.seekg(gguf_get_data_offset(gguf.get()) + gguf_get_tensor_offset(gguf.get(),id));
        model.read(reinterpret_cast<char *>(raw.data()), raw.size());
        require(model.good(), "cannot read model weights");
'''+src[b:]
a=src.index('            for (size_t i = 0; i < input.size(); ++i)')
b=src.index('            for (int row',a)
src=src[:a]+'''            const char * activation_path = std::getenv("SCREEN_ACTIVATION");
            require(activation_path && rows == 1, "expected one captured activation row");
            std::ifstream activation(activation_path, std::ios::binary);
            activation.read(reinterpret_cast<char *>(input.data()), input.size() * sizeof(float));
            require(activation.good() && activation.peek() == EOF, "activation size mismatch");
            const auto q8_stride = ggml_type_size(GGML_TYPE_Q8_0);
            require(ggml_blck_size(GGML_TYPE_Q8_0) == 32 && q8_stride == 34, "unexpected Q8_0 layout");
            std::vector<uint8_t> quantized(ggml_row_size(GGML_TYPE_Q8_0, k));
            ggml_get_type_traits_cpu(GGML_TYPE_Q8_0)->from_float(input.data(), quantized.data(), k);
            int single_groups = 0;
            for (int g = 0; g < k / 32; ++g) {
                const auto * q = reinterpret_cast<const int8_t *>(quantized.data() + g * q8_stride + 2);
                bool fits = true;
                for (int j = 0; j < 8; ++j) {
                    const int i = j * 4;
                    const int span = std::abs(q[i]) + std::abs(q[i+1]) + std::abs(q[i+2]) + std::abs(q[i+3]);
                    fits &= span <= 255;
                }
                single_groups += fits;
            }
            std::fprintf(stderr, "capture: groups_single=%d groups_total=%d\\n", single_groups, k / 32);
'''+src[b:]
src=src.replace('ggml_set_name(weight, "blk.0.attn_q.weight");','ggml_set_name(weight, std::getenv("SCREEN_WEIGHT"));')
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
    ('exact',tuned,[n/'tuned-repack.o',root/'numerics/q8-backend.o']),
    ('single',tuned,[n/'tuned-repack.o',root/'lut-single-screen/q8-backend.o']),
]:
    cmd=shlex.split((build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(obj)
    cmd[cmd.index('-o')+1]=str(out/f'{name}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,override))
    run(cmd,build)
