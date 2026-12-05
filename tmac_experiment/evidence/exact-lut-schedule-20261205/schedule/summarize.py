from pathlib import Path
from statistics import median
import json
p = Path(__file__).resolve().parent
summary=[]
modes=('native','cyclic256','contiguous256','cyclic128','contiguous128')
for weights in ('hot','stream'):
    samples={mode:[] for mode in modes}
    for i in range(3):
        for mode in modes:
            stem=p/f'r{i}-{mode}'
            assert stem.with_suffix('.bin').read_bytes()==(p/f'r{i}-native.bin').read_bytes()
            row=next(row for row in map(json.loads,stem.with_suffix('.jsonl').read_text().splitlines())
                     if row['weight_mode']==weights)
            assert row['status']=='pass' and row['nmse']<=0.0005 and len(row['samples_us'])==10
            samples[mode].append(row['samples_us'])
    times={mode:median(x for a in arrays for x in a) for mode,arrays in samples.items()}
    for mode in modes[1:]:
        summary.append({'mode':mode,'weights':weights,'native_us':times['native'],'candidate_us':times[mode],
                        'native_over_candidate':times['native']/times[mode],'samples_per_mode':30,
                        'round_speedups':[median(n)/median(c) for n,c in zip(samples['native'],samples[mode])]})
data=json.dumps(summary,indent=2)+'\n'
(p/'summary.json').write_text(data)
print(data,end='')
