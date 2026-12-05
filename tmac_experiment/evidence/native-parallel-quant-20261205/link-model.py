from pathlib import Path
import json
import shlex
import subprocess

out = Path(__file__).resolve().parent
build = out.parent/'small/native-build'
for target, name in [('tmac-latest-logits','logits'), ('llama-bench','bench')]:
    link = next(build.rglob(target+'.dir/link.txt'))
    cmd = shlex.split(link.read_text())
    cmd[cmd.index('-o')+1] = str(out/('quant-'+name))
    idx = next(i for i,a in enumerate(cmd) if a.endswith('/libggml-cpu.a'))
    cmd[idx:idx] = [str(out/'quant-repack.o')]
    print(json.dumps({'command':cmd,'cwd':str(link.parents[2])}),flush=True)
    subprocess.run(cmd,cwd=link.parents[2],check=True)
