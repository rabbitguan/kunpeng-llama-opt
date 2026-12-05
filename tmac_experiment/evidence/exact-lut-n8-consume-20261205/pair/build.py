import json
from pathlib import Path
import subprocess

p = Path(__file__).resolve().parent
base=p.parent/'lut-n8-reuse-screen'
entries=[]
for line in (base/'build.log').read_text().splitlines():
    if line.startswith('{"cwd"'):
        entries.append(json.loads(line))
compiler=next(e for e in entries if e['command'][-1].endswith('/q8-backend.cpp'))
linker=next(e for e in entries if str(base/'reuse-captured') in e['command'])
source=(p.parent/'lut-n8-reuse-screen/q8-backend.cpp').read_text()
original=(p.parent/'lut-n8-reuse-screen/reuse.h').read_text()
candidate=(p/'pair.h').read_text()
(p/'q8-lut.h').write_text(candidate)
import difflib
def patch(label, original, changed):
    (p/(label+'.patch')).write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/'+label,'b/'+label)))
patch('kernel',original,candidate)
a=source.index('            const int full_rows = ')
changed=source[:a]+'''            static const bool pair_consumer = std::getenv("TMAC_EXACT_N8_PAIRS") != nullptr;
'''+source[a:]
line = '                q8_lut::tile8(k, channels, weights + tile * (channels / 8) * (k / 32) * 144, tables, outputs);'
assert changed.count(line)==1
changed=changed.replace(line,'''                const auto * packed = weights + tile * (channels / 8) * (k / 32) * 144;
                if (pair_consumer) {
                    for (int i = 0; i < 8; i += 2) {
                        q8_lut::tile_pair(k, channels, packed, tables + i, outputs + i);
                    }
                } else {
                    q8_lut::tile8(k, channels, packed, tables, outputs);
                }''')
changed=changed.replace('full_rows ? 8 : 1','full_rows ? (pair_consumer ? 2 : 8) : 1')
patch('dispatch',source,changed)
cpp=p/'q8-backend.cpp'
cpp.write_text(changed)
for entry in (compiler, linker):
    cmd=[arg.replace(str(base/'q8-backend.o'),str(p/'q8-backend.o')).replace(str(base/'reuse-captured'),str(p/'reuse-captured')).replace(str(base/'q8-backend.cpp'),str(cpp)) for arg in entry['command']]
    print(json.dumps({'cwd':entry['cwd'],'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=entry['cwd'],check=True)
