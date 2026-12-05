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
header = (numerics/'q8-lut.h').read_text()
candidate = header.replace('& 63', '& 15').replace('/ 64', '/ 16').replace('vshlq_n_s16(hi, 6)', 'vshlq_n_s16(hi, 4)')
start = candidate.index('            int16x8_t l[4]')
end = candidate.index('            auto dot', start)
candidate = candidate[:start] + '''            int8x16_t low_lanes = vdupq_n_s8(0);
            int8x16_t low_high_lanes = vdupq_n_s8(0);
            int8x16_t high_first_lanes = vdupq_n_s8(0);
            int8x16_t high_first_high_lanes = vdupq_n_s8(0);
            int8x16_t high_last_lanes = vdupq_n_s8(0);
            int8x16_t high_last_high_lanes = vdupq_n_s8(0);
            // Low digits are 0..15. High digits are -32..31, so widen after four groups.
            for (int j = 0; j < 4; ++j) {
                const auto w0 = vld1q_u8(a + 16*j);
                const auto w1 = vld1q_u8(a + 16*(j + 4));
                const auto l0 = vandq_u8(w0, mask), h0 = vshrq_n_u8(w0, 4);
                const auto l1 = vandq_u8(w1, mask), h1 = vshrq_n_u8(w1, 4);
                const auto lo0 = vld1q_s8(table[g].lo[j]), lo1 = vld1q_s8(table[g].lo[j + 4]);
                const auto hi0 = vld1q_s8(table[g].hi[j]), hi1 = vld1q_s8(table[g].hi[j + 4]);
                low_lanes = vaddq_s8(low_lanes, vaddq_s8(vqtbl1q_s8(lo0, l0), vqtbl1q_s8(lo1, l1)));
                low_high_lanes = vaddq_s8(low_high_lanes, vaddq_s8(vqtbl1q_s8(lo0, h0), vqtbl1q_s8(lo1, h1)));
                high_first_lanes = vaddq_s8(high_first_lanes, vqtbl1q_s8(hi0, l0));
                high_first_high_lanes = vaddq_s8(high_first_high_lanes, vqtbl1q_s8(hi0, h0));
                high_last_lanes = vaddq_s8(high_last_lanes, vqtbl1q_s8(hi1, l1));
                high_last_high_lanes = vaddq_s8(high_last_high_lanes, vqtbl1q_s8(hi1, h1));
            }
            const auto b0 = join(vmovl_s8(vget_low_s8(low_lanes)),
                vaddl_s8(vget_low_s8(high_first_lanes), vget_low_s8(high_last_lanes)));
            const auto b1 = join(vmovl_high_s8(low_lanes), vaddl_high_s8(high_first_lanes, high_last_lanes));
            const auto b2 = join(vmovl_s8(vget_low_s8(low_high_lanes)),
                vaddl_s8(vget_low_s8(high_first_high_lanes), vget_low_s8(high_last_high_lanes)));
            const auto b3 = join(vmovl_high_s8(low_high_lanes), vaddl_high_s8(high_first_high_lanes, high_last_high_lanes));
''' + candidate[end:]
(out/'q8-lut.h').write_text(candidate)
(out/'compact.patch').write_text(''.join(difflib.unified_diff(header.splitlines(True),candidate.splitlines(True),'a/q8-lut.h','b/q8-lut.h')))
src = out/'q8-backend.cpp'
src.write_bytes((numerics/'q8-backend.cpp').read_bytes())
obj = out/'q8-backend.o'
entry = next(e for e in json.loads((build/'compile_commands.json').read_text()) if e['file'].endswith('/tuned-backend.cpp'))
cmd = shlex.split(entry['command'])
cmd[cmd.index('-o')+1] = str(obj)
cmd[-1] = str(src)

def run(cmd,cwd):
    print(json.dumps({'cwd':str(cwd),'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=cwd,check=True)

run(cmd,entry['directory'])
cmd = shlex.split((build/'CMakeFiles/tmac-latest-check.dir/link.txt').read_text())
cmd[cmd.index('-o')+1] = str(out/'compact-operator')
idx = cmd.index('llama/ggml/src/libggml-cpu.a')
cmd[idx:idx] = [str(reference/'tuned-repack.o'), str(obj)]
run(cmd,build)
guard = out/'tile-guard.cpp'
guard.write_text((numerics/'tile-guard.cpp').read_text())
cmd = json.loads((numerics/'tile-guard-retry.log').read_text().splitlines()[0])
cmd = [str(guard) if a.endswith('/tile-guard.cpp') else str(out/'tile-guard') if a.endswith('/tile-guard') else a for a in cmd]
run(cmd,build)
