"""Route a pressure-stratified sample and count nextpnr routed wire entries."""
from pathlib import Path
import csv
import json
import subprocess
import sys
ROOT = Path(__file__).resolve().parent
for n in (299,306):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from search306 import cuts
from compose import verify,build


def sample():
    with (ROOT.parent/'stage327/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    ids = [r['id'] for r in rows if r['front']=='1']+['0','329']
    for p in sorted({r['pressure'] for r in rows}):
        ids.append(next(r['id'] for r in rows if r['pressure']==p))
    return {i:rows[int(i)] for i in ids}


def router(path,root,mode,top,fields,extra=None,seeds=(1,2,3)):
    script = f'read_verilog design.v; synth_ice40 -top {top} -json net.json'
    subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
    with (root/f'rows_{mode}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for seed in seeds:
            args = ['yowasp-nextpnr-ice40','--hx8k','--package','ct256','--json','net.json',
                    '--report','report.json','--seed',str(seed),'--freq','50','--timing-allow-fail',
                    '--pcf-allow-unconstrained','--write','routed.json']
            subprocess.run(args,cwd=path,check=True)
            report = json.loads((path/'report.json').read_text())
            nets = json.loads((path/'routed.json').read_text())['modules']['top']['netnames']
            wires = set()
            for net in nets.values():
                route = net['attributes'].get('ROUTING','')
                if route.strip():
                    parts = route.split(';')
                    assert len(parts)%3==0,repr(route[:100])
                    wires.update(parts[::3])
            assert len(wires)>0
            util = report['utilization']
            mhz, = report['fmax'].values()
            out.writerow([mode,seed,util['ICESTORM_LC']['used'],util['ICESTORM_RAM']['used'],
                          mhz['achieved'],*fields,len(wires),
                          *(extra(report) if extra else [])])
            f.flush()


def run(root,bank):
    if len(sys.argv)>1:
        key = sys.argv[1]
        levels = cuts(int(bank[key]['mask'])).tolist()
        verify(root,key,levels,build('pairs',levels),router=router)
    else:
        parts = [(root/f'rows_{k}.csv').read_text() for k in bank]
        assert all(len(p.splitlines())==3 for p in parts)
        (root/'raw.csv').write_text('mode,route,cells,ram,MHz,beats,queries,cycles,wires\n'+''.join(parts))


if __name__=='__main__':
    run(ROOT,sample())
