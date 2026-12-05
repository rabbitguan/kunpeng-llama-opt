from pathlib import Path
import json

d = Path(__file__).resolve().parent
src = d.parent/'layer-diagnostic'
t = src/'native.bin'
captures = []
with (src/'native.bin.tensors').open('rb') as f:
    for line in t.with_suffix('.bin.tsv').read_text().splitlines():
        step, _, direction, _, _, name, offset, n = line.split('\t')
        if direction == 'input' and name == 'blk.1.ffn_down.weight':
            f.seek(int(offset))
            data = f.read(int(n)*4)
            assert len(data)==14336*4
            captures.append((int(step),data))
assert len(captures)==6
(d/'ffn-inputs.bin').write_bytes(b''.join(data for _,data in captures))
(d/'captures.json').write_text(json.dumps({'steps':[step for step,_ in captures], 'row_policy':'cycle six captured rows to fill requested batch'},indent=2)+'\n')
