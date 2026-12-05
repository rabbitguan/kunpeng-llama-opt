import json
from pathlib import Path
import subprocess

p = Path(__file__).resolve().parent
base=p.parent/'lut-n8-specialized-consume-screen'
entries=[]
for line in (base/'build.log').read_text().splitlines():
    if line.startswith('{"cwd"'):
        entries.append(json.loads(line))
compiler=next(e for e in entries if e['command'][-1].endswith('/q8-backend.cpp'))
linker=next(e for e in entries if str(base/'reuse-captured') in e['command'])
source=(base/'q8-backend.cpp').read_text()
original=(base/'specialized.h').read_text()
candidate=(p/'sparse.h').read_text()
(p/'q8-lut.h').write_text(candidate)
import difflib
def patch(label, original, changed):
    (p/(label+'.patch')).write_text(''.join(difflib.unified_diff(original.splitlines(True),changed.splitlines(True),'a/'+label,'b/'+label)))
patch('kernel',original,candidate)
changed=source
cpp=p/'q8-backend.cpp'
cpp.write_text(changed)
for entry in (compiler, linker):
    cmd=[arg.replace(str(base/'q8-backend.o'),str(p/'q8-backend.o')).replace(str(base/'reuse-captured'),str(p/'reuse-captured')).replace(str(base/'q8-backend.cpp'),str(cpp)) for arg in entry['command']]
    print(json.dumps({'cwd':entry['cwd'],'command':cmd}),flush=True)
    subprocess.run(cmd,cwd=entry['cwd'],check=True)
