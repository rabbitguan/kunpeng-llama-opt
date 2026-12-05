import json
from pathlib import Path
import subprocess

out=Path(__file__).resolve().parent
root=out.parent
cmd=json.loads((root/'numerics/tile-guard-retry.log').read_text().splitlines()[0])
cmd=[str(out/'capture-stats.cpp') if arg.endswith('/tile-guard.cpp') else
     str(out/'capture-stats') if arg.endswith('/tile-guard') else arg for arg in cmd]
print(json.dumps(cmd),flush=True)
subprocess.run(cmd,cwd=root/'small/tuned-build',check=True)
