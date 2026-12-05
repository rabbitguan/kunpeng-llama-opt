import json
from pathlib import Path
from statistics import median

path = Path(__file__).resolve().parent
summary = []
for depth in (0, 1024):
    samples = {'native':[], 'quant':[]}
    for i in range(3):
        for variant, repeats in samples.items():
            row, = json.loads((path/f'confirm-r{i}-d{depth}-{variant}.json').read_text())
            assert (row['n_prompt'],row['n_gen'],row['n_depth'],row['n_threads']) == (0,128,depth,32)
            assert len(row['samples_ts']) == len(row['samples_ns']) == 1
            assert row['samples_ts'][0] > 0
            repeats.extend(row['samples_ts'])
    summary.append({'case':f'tg128_d{depth}', 'samples_tps': samples,
                    'throughput_ratio': median(samples['quant']) / median(samples['native']),
                    'round_ratios':[b/a for a,b in zip(samples['native'],samples['quant'])]})
result = json.dumps(summary, indent=2)+'\n'
(path/'confirm-summary.json').write_text(result)
print(result, end='')
