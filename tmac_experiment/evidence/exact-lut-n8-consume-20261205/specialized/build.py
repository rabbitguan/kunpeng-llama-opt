import json
from pathlib import Path
import subprocess

p = Path(__file__).resolve().parent
base=p.parent/'lut-n8-pair-consume-screen'
entries=[]
for line in (base/'build.log').read_text().splitlines():
    if line.startswith('{"cwd"'):
        entries.append(json.loads(line))
compiler=next(e for e in entries if e['command'][-1].endswith('/q8-backend.cpp'))
linker=next(e for e in entries if str(base/'reuse-captured') in e['command'])
source=(base/'q8-backend.cpp').read_text()
original=(base/'pair.h').read_text()
candidate=(p/'specialized.h').read_text()
(p/'q8-lut.h').write_text(candidate)
import difflib
def patch(label, original, changed):
    (p/(label+'.patch')).write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/'+label,'b/'+label)))
patch('kernel',original,candidate)
line = '                    for (int i = 0; i < 8; i += 2) {'
assert source.count(line)==1
changed=source.replace(line,'''                    static const bool specialize_pairs = std::getenv("TMAC_EXACT_N8_SPECIALIZED") != nullptr;
                    const auto consume = specialize_pairs ? q8_lut::tile_pair_specialized : q8_lut::tile_pair;
                    for (int i = 0; i < 8; i += 2) {''').replace('q8_lut::tile_pair(k, channels, packed,', 'consume(k, channels, packed,')
patch('dispatch',source,changed)
cpp=p/'q8-backend.cpp'
cpp.write_text(changed)
for entry in (compiler, linker):
    cmd=[arg.replace(str(base/'q8-backend.o'),str(p/'q8-backend.o')).replace(str(base/'reuse-captured'),str(p/'reuse-captured')).replace(str(base/'q8-backend.cpp'),str(cpp)) for arg in entry['command']]
    print(json.dumps({'cwd':entry['cwd'],'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=entry['cwd'],check=True)
