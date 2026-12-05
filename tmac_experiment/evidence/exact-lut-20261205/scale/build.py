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
header = (root/'lut-pack-screen/q8-lut.h').read_text()
changed_header = header.replace('const half * scales, ', '')
changed_header = changed_header.replace('(col / 8) * (k / 32) + g) * 128', '(col / 8) * (k / 32) + g) * 144')
changed_header = changed_header.replace('vld1q_f16(scales + g * channels + col)',
    'vld1q_f16(reinterpret_cast<const half *>(a + 128))')
(out/'q8-lut.h').write_text(changed_header)
(out/'scale-consumer.patch').write_text(''.join(difflib.unified_diff(header.splitlines(True),changed_header.splitlines(True),'a/q8-lut.h','b/q8-lut.h')))
original = (root/'lut-pack-screen/q8-backend.cpp').read_text()
changed = original.replace(') * groups + g) * 128;', ') * groups + g) * 144;')
changed = changed.replace('auto * scale = scales + (tile * groups + g) * channels + panel * 8;',
                          'auto * scale = reinterpret_cast<half *>(packed + 128);')
a = changed.index('    const bool panel_major = exact_lut(c);')
z = changed.index('    memset(weights,',a)
sub = changed[a:z].replace('    const bool panel_major = exact_lut(c);',
                             '    const bool panel_major = exact_lut(c);')
sub = sub.replace('if (panel_major && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__)', 'if (panel_major)')
sub = sub.replace('        const size_t groups', '        static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "little-endian exact LUT layout");\n        const size_t groups',1)
changed = changed[:a]+sub+changed[z:]
changed = changed.replace('                const size_t panel_out = (((tile * (bm / (2 * si)) + block) * (kg / kf) + ki / kf) * kf + ki % kf) * si + input;\n                weights[panel_major ? panel_out : out]', '                weights[out]')
a = changed.index('            const auto * weights',changed.index('        auto * local = workspace'))
z = changed.index('            if (params->ith == 0',a)
sub = changed[a:z]
sub = sub.replace('            const auto * scales = reinterpret_cast<const half *>(weights + aligned(size_t(m) * k / 2));\n','')
sub = sub.replace('weights + tile * channels * k / 2, scales + tile * channels * (k / 32),','weights + tile * (channels / 8) * (k / 32) * 144,')
assert sub.count('q8_lut::tile') == 1 and 'scales +' not in sub
changed = changed[:a]+sub+changed[z:]
src = out/'q8-backend.cpp'
src.write_text(changed)
(out/'scale-pack.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/q8-backend.cpp','b/q8-backend.cpp')))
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
    ('scale',build,[reference/'tuned-repack.o',obj]),
    ('pack',build,[reference/'tuned-repack.o',root/'lut-pack-screen/q8-backend.o']),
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
