import json
import shlex
import subprocess
from pathlib import Path

out=Path(__file__).resolve().parent
root=out.parent
build=root/'small/tuned-build'
for variant, folder in [('generic','lut-layout-screen'),('fast','lut-pack-screen')]:
    for name, target in [('bench','llama-bench'),('logits','tmac-latest-logits')]:
        link=next(build.rglob(target+'.dir/link.txt'))
        cmd=shlex.split(link.read_text())
        cmd[cmd.index('-o')+1]=str(out/f'{variant}-{name}')
        idx=next(i for i,arg in enumerate(cmd) if arg.endswith('/libggml-cpu.a'))
        cmd[idx:idx]=[str(root/'numerics-4x4/tuned-repack.o'),str(root/folder/'q8-backend.o')]
        print(json.dumps({'cwd':str(link.parents[2]),'command':cmd}),flush=True)
        subprocess.run(cmd,cwd=link.parents[2],check=True)
