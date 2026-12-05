from collections import defaultdict
from pathlib import Path
from statistics import median
import json

p = Path(__file__).resolve().parent
summary=[]
for f in sorted(p.glob('r0-*.log')):
    data = defaultdict(list)
    for line in f.read_text().splitlines():
        if line.startswith('screen_stage,'):
            _,worker,seq,rows,*values = line.split(',')
            assert rows=='1'
            data[int(worker)].append(tuple(map(float,values)))
    assert len(data)==32 and len(data[0])==36
    del data[0][1]
    assert all(len(samples)==35 for samples in data.values())
    for mode,indices in [('hot',range(12,22)),('stream',range(25,35))]:
        def critical(f):
            return median(max(f(samples[i]) for samples in data.values()) for i in indices)
        summary.append({
            'run':f.stem,'weights':mode,
            'prepare_us':critical(lambda a:a[1]),'ready_barrier_us':critical(lambda a:a[1]+a[2]),
            'consume_us':critical(lambda a:a[3]),
            'tiles_per_worker_max':critical(lambda a:a[5]),
            'active_workers':median(sum(samples[i][5]>0 for samples in data.values()) for i in indices),
        })
result=json.dumps(summary,indent=2)+'\n'
(p/'summary.json').write_text(result)
print(result,end='')
