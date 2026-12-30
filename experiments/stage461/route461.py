"""Extract routed register loads for a frozen Stage 460 head."""
from pathlib import Path
import csv
import sys
import tempfile
import subprocess
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (455,458):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from combined458 import T, Decoder, corpus, build, operands, fields, WIDTHS, table
from dot455 import circuit


def frozen(seed,cal):
    with (ROOT.parent/'stage460/starts.csv').open() as f:
        row = min((r for r in csv.DictReader(f) if int(r['seed'])==seed and r['start']!='prior'),
                  key=lambda r:int(r['train']))
    order = np.array(list(row['schedule']),dtype=int).reshape(24,4)
    return order,[table(w,'full',x) for w,x in zip(WIDTHS,fields(cal,order))]


def synth(path,codes):
    (path/'design.v').write_text(circuit(codes,'both'))
    subprocess.run(['yowasp-yosys','-q','-p','read_verilog design.v; synth_ice40 -top head -json net.json'],
                   cwd=path,check=True)


def route(path,seed):
    subprocess.run(['yowasp-nextpnr-ice40','--hx8k','--package','ct256','--json','net.json',
                    '--write','routed.json','--seed',str(seed),'--freq','50','--timing-allow-fail',
                    '--pcf-allow-unconstrained'],cwd=path,check=True)
    return next(iter(json.loads((path/'routed.json').read_text())['modules'].values()))


def extract(path,m):
    from collections import Counter
    n = json.loads((path/'net.json').read_text())['modules']['head']
    loads = Counter(b for c in m['cells'].values() for pin,bits in c['connections'].items()
                    if c['port_directions'][pin]=='input' for b in bits)
    drivers = {b for c in m['cells'].values() if c['type']=='ICESTORM_LC'
               and int(c['parameters']['DFF_ENABLE'],2) for b in c['connections']['O']}
    nets = m['netnames']
    names = {}
    for name,d in n['netnames'].items():
        for i,b in enumerate(d['bits']):
            k = name+(f'[{i}]' if len(d['bits'])>1 else '')
            if k+'$SB_IO_OUT' in nets:
                k += '$SB_IO_OUT'
            if k in nets and nets[k]['bits'][0] in drivers:
                names.setdefault(b,set()).add(k)
    seen = set()
    targets = ['x','bus']+[f'mac.lane[{i}].{v}' for i in range(4)
                           for v in ('a','b','product','acc','e1')]
    for name in targets:
        for i,b in enumerate(n['netnames'][name]['bits']):
            assert len(names.get(b,[]))==1,(name,i,b,names.get(b))
            net = nets[next(iter(names[b]))]
            bit = net['bits'][0]
            assert bit not in seen
            seen.add(bit)
            parts = net['attributes']['ROUTING'].split(';')
            assert len(parts)%3==0 and loads[bit]>0
            yield name,i,loads[bit],len(parts)//3
    assert len(seen)==240


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,rows = corpus(ROOT.parent/'stage352')
    api = build(path)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed placement signal bit sinks wires'.split())
        for seed in (116,117,118):
            cal = operands(Decoder(api,seed),rows,4)
            synth(path,frozen(seed,cal)[1])
            for placement in (1,2,3):
                for row in extract(path,route(path,placement)):
                    out.writerow([seed,placement,*row])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
