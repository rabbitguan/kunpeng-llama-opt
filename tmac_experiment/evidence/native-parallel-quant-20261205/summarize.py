import json
from pathlib import Path
from statistics import median

path = Path(__file__).resolve().parent
summary = []
for mode in ('hot', 'stream'):
    runs = []
    for i in range(3):
        paths = [path/f'quant-r{i}-{name}-14336-4096' for name in ('native', 'quant')]
        assert paths[0].with_suffix('.bin').read_bytes() == paths[1].with_suffix('.bin').read_bytes()
        rows = [next(row for row in map(json.loads, stem.with_suffix('.jsonl').read_text().splitlines()) if row['weight_mode'] == mode) for stem in paths]
        for row in rows:
            assert row['status'] == 'pass' and row['nmse'] <= 0.0005
            assert len(row['samples_us']) == 10
        runs.append([row['samples_us'] for row in rows])
    native, candidate = (median(value for run in runs for value in run[j]) for j in (0, 1))
    summary.append({
        'mode': mode, 'native_us': native, 'candidate_us': candidate,
        'speedup': native / candidate, 'samples_per_mode': 30,
        'round_speedups': [median(a) / median(b) for a, b in runs],
    })
result = json.dumps(summary, indent=2) + '\n'
(path/'summary.json').write_text(result)
print(result, end='')
