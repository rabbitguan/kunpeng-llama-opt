import json
import math
from pathlib import Path
from statistics import median
import struct

d = Path(__file__).resolve().parent
modes = ('native', 'sparse', 'paired_byte')
summaries=[]
for weight in ('hot','stream'):
    samples={mode:[] for mode in modes}
    for r in range(3):
        for mode in modes:
            stem=d/f'r{r}-{mode}'
            rows=map(json.loads,stem.with_suffix('.jsonl').read_text().splitlines())
            row=next(row for row in rows if row['weight_mode']==weight and row['rows']==8)
            assert row['status']=='pass' and row['nmse']<=0.0005 and len(row['samples_us'])==10
            samples[mode].append(row['samples_us'])
        assert (d/f'r{r}-paired_byte.bin').read_bytes()==(d/f'r{r}-sparse.bin').read_bytes()
    medians={mode:median(x for round in arrays for x in round) for mode,arrays in samples.items()}
    summaries.append({'rows':8,'weights':weight,'median_us':medians,'samples_per_mode':30,
        'native_over_paired_byte':medians['native']/medians['paired_byte'],
        'sparse_over_paired_byte':medians['sparse']/medians['paired_byte'],
        'round_native_over_paired_byte':[median(a)/median(b) for a,b in zip(samples['native'],samples['paired_byte'])]})
a=struct.iter_unpack('<f',(d/'r0-native.bin').read_bytes())
b=struct.iter_unpack('<f',(d/'r0-paired_byte.bin').read_bytes())
pairs=[(x,y) for (x,),(y,) in zip(a,b)]
assert len(pairs)==8*4096 and all(math.isfinite(x) and math.isfinite(y) for x,y in pairs)
ratio=sum((x-y)**2 for x,y in pairs)/sum(x*x for x,_ in pairs)
report={'timings':summaries,'paired_byte_vs_native_nmse':ratio,
        'paired_byte_vs_native_max_abs':max(abs(x-y) for x,y in pairs)}
(d/'summary.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
