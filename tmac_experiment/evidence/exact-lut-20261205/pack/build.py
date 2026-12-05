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
header = root/'lut-layout-screen/q8-lut.h'
(out/'q8-lut.h').write_bytes(header.read_bytes())
src = out/'q8-backend.cpp'
original = (root/'lut-layout-screen/q8-backend.cpp').read_text()
marker = '    const bool panel_major = exact_lut(c);'
assert original.count(marker)==1
addition = '''    if (panel_major && ggml_cpu_is_little_endian()) {
        const size_t groups = k / 32;
        const size_t channels = bm / 4;
        for (size_t tile = 0; tile < m / channels; ++tile) {
            for (size_t panel = 0; panel < channels / 8; ++panel) {
                for (size_t g = 0; g < groups; ++g) {
                    auto * packed = weights + ((tile * (channels / 8) + panel) * groups + g) * 128;
                    auto * scale = scales + (tile * groups + g) * channels + panel * 8;
                    for (size_t lane = 0; lane < 8; ++lane) {
                        const auto & block = raw[((tile * channels + panel * 8 + lane) * groups + g)];
                        memcpy(scale + lane, &block.d, sizeof(block.d));
                        for (size_t j = 0; j < 8; ++j) {
                            uint32_t qs;
                            memcpy(&qs, block.qs + (j % 4) * 4, sizeof(qs));
                            qs >>= (j / 4) * 4;
                            // Collect one bit from each of the four byte lanes, in column order.
                            auto nibble = [qs](unsigned bit) {
                                const uint32_t lanes = (qs >> bit) & 0x01010101u;
                                return uint8_t((lanes * 0x01020408u) >> 24);
                            };
                            packed[j * 16 + lane] = nibble(0) | (nibble(2) << 4);
                            packed[j * 16 + lane + 8] = nibble(1) | (nibble(3) << 4);
                        }
                    }
                }
            }
        }
        return;
    }
'''
addition = addition.replace('panel_major && ggml_cpu_is_little_endian()', 'panel_major && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__')
changed = original.replace(marker,marker+'\n'+addition)
src.write_text(changed)
(out/'pack.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/q8-backend.cpp','b/q8-backend.cpp')))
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
    ('pack',build,[reference/'tuned-repack.o',obj]),
    ('layout',build,[reference/'tuned-repack.o',root/'lut-layout-screen/q8-backend.o']),
    ('native',small/'native-build',[reference/'native-repack.o']),
]:
    cmd = shlex.split((target_build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
    cmd[cmd.index('CMakeFiles/tmac-latest-check.dir/check.cpp.o')]=str(root/'lut-captured-screen/check-captured.o')
    cmd[cmd.index('-o')+1]=str(out/f'{target}-captured')
    idx=cmd.index('llama/ggml/src/libggml-cpu.a')
    cmd[idx:idx]=list(map(str,backend))
    run(cmd,target_build)
