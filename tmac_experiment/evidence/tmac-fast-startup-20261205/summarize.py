import json
from pathlib import Path
from statistics import median
import re

out = Path(__file__).resolve().parent
results={}
for mode,count in [('native',3),('fast',3),('generic',1)]:
    samples=[]
    for i in range(count):
        stem=out/f'start-{mode}-{i}'
        trace=stem.with_suffix('.log').read_text()
        line=re.findall(r'model_load_and_pack_ms=([0-9.]+)',trace)
        assert len(line)==1
        row,=json.loads(stem.with_suffix('.json').read_text())
        assert (row['n_prompt'],row['n_gen'],row['n_depth'],row['n_threads'])==(0,1,0,32)
        samples.append(float(line[0]))
    results[mode]={'samples_ms':samples,'median_ms':median(samples)}
record={'protocol':'mmap model load and runtime weight packing, shared page cache; one-token smoke throughput excluded',
        'results':results,
        'generic_over_fast':results['generic']['median_ms']/results['fast']['median_ms'],
        'fast_over_native':results['fast']['median_ms']/results['native']['median_ms']}
(out/'summary.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
