from collections import defaultdict
import json
from pathlib import Path
from statistics import median

p = Path(__file__).resolve().parent
result=[]
for mode in ('specialized', 'sparse'):
    data=defaultdict(list)
    for line in (p/f'profile-{mode}.log').read_text().splitlines():
        if line.startswith('screen_stage,'):
            _,worker,_,rows,*values=line.split(',')
            assert rows=='8'
            data[int(worker)].append(tuple(map(float,values)))
    assert len(data)==32 and len(data[0])==36
    del data[0][1]
    assert all(len(worker)==35 for worker in data.values())
    for weight, indices in [('hot',range(12,22)),('stream',range(25,35))]:
        def peak(f):
            return median(max(f(worker[i]) for worker in data.values()) for i in indices)
        result.append({'mode':mode,'weights':weight,'prepare_us':peak(lambda x:x[1]),
                       'prepare_plus_barrier_us':peak(lambda x:x[1]+x[2]),
                       'consume_us':peak(lambda x:x[3])})
(p/'profile-summary.json').write_text(json.dumps(result,indent=2)+'\n')
print(json.dumps(result,indent=2))
