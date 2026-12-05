from pathlib import Path
from statistics import median
import json

p = Path(__file__).resolve().parent
summary=[]
for k,m in ((14336,4096),):
    for weights in ('hot','stream'):
        modes = {name: [] for name in ('native','scale','prefetch')}
        for r in range(3):
            def stem(name):
                return p/f'r{r}-{name}-{k}-{m}'
            assert stem('scale').with_suffix('.bin').read_bytes() == stem('prefetch').with_suffix('.bin').read_bytes()
            for name,samples in modes.items():
                rows = map(json.loads,stem(name).with_suffix('.jsonl').read_text().splitlines())
                row = next(row for row in rows if row['weight_mode']==weights and row['rows']==1)
                assert row['status']=='pass' and row['nmse']<=0.0005 and len(row['samples_us'])==10
                samples.append(row['samples_us'])
        medians = {name: median(s for batch in data for s in batch) for name,data in modes.items()}
        summary.append({'K':k,'M':m,'weights':weights,'median_us':medians,'samples_per_mode':30,
                        'native_over_prefetch':medians['native']/medians['prefetch'],
                        'scale_over_prefetch':medians['scale']/medians['prefetch'],
                        'round_scale_over_prefetch':[median(a)/median(b) for a,b in zip(modes['scale'],modes['prefetch'])]})
result = json.dumps(summary,indent=2)+'\n'
(p/'summary.json').write_text(result)
print(result,end='')
