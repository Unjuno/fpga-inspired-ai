"""Duplicate post-synthesis weight registers and repartition LUT inputs."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
import csv
import json
import re
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage461'))
from route461 import T, Decoder, build, corpus, operands, frozen, synth


def split(sinks,placed,mode):
    if mode=='alternate':
        return sorted(sinks)[::2]
    coords = {}
    for key in sinks:
        bel = placed['cells'][key[0]+'_LC']['attributes']['NEXTPNR_BEL']
        coords[key] = tuple(map(int,re.match(r'X(\d+)/Y(\d+)/',bel).groups()))
    span = [max(v[i] for v in coords.values())-min(v[i] for v in coords.values())
            for i in (0,1)]
    axis = int(span[1]>span[0])
    return sorted(sinks,key=lambda k:(coords[k][axis],coords[k][1-axis],k))[:(len(sinks)+1)//2]


def replicate(design,placed,mode,targets=None,operand="b"):
    net = deepcopy(design)
    n = net['modules']['head']
    cells = n['cells']
    new = max(b for c in cells.values() for bits in c['connections'].values()
              for b in bits if isinstance(b,int))+1
    copies = {}
    for lane in ([-1] if operand=='bus' else range(4)):
        signal = 'bus' if lane==-1 else f'mac.lane[{lane}].{operand}'
        for bit,b in enumerate(n['netnames'][signal]['bits']):
            if targets is not None:
                if (lane,bit) not in targets:
                    continue
            elif mode!='all' and bit not in (2,5):
                continue
            driver, = [c for c in cells.values() if c['connections'].get('Q')==[b]]
            assert driver['type']=='SB_DFFESR'
            sinks = [(k,p) for k,c in cells.items() for p,v in c['connections'].items()
                     if b in v and c['port_directions'][p]=='input']
            if operand=='bus':
                sinks = [(k,p) for k,p in sinks if cells[k]['type']=='SB_LUT4']
            assert sinks and all(cells[k]['type']=='SB_LUT4' for k,p in sinks)
            name = f'copy_{lane}_{bit}' if lane>=0 else f'copy_bus_{bit}'
            cells[name] = deepcopy(driver)
            cells[name]['connections']['Q'] = [new]
            n['netnames'][name] = dict(hide_name=0,bits=[new],attributes={})
            for k,p in split(sinks,placed,mode):
                cells[k]['connections'][p] = [new]
            copies[new] = (name,b)
            new += 1
    # Collapse equal registers and require the entire original JSON back.
    check = deepcopy(net)
    m = check['modules']['head']
    for q,(name,b) in copies.items():
        clone = m['cells'].pop(name)
        assert clone['connections']['Q']==[q]
        clone['connections']['Q']=[b]
        assert clone in m['cells'].values()
        del m['netnames'][name]
        for c in m['cells'].values():
            for p,v in c['connections'].items():
                if v==[q]:
                    c['connections'][p]=[b]
    assert check==design
    return net


def run(job,details=False):
    design,seed,mode = job
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/'net.json').write_text(json.dumps(design))
        subprocess.run(['yowasp-nextpnr-ice40','--hx8k','--package','ct256','--json','net.json',
                        '--write','routed.json','--report','report.json','--seed',str(seed),
                        '--freq','50','--timing-allow-fail','--pcf-allow-unconstrained'],
                       cwd=path,check=True,stderr=subprocess.PIPE)
        m = next(iter(json.loads((path/'routed.json').read_text())['modules'].values()))
        report = json.loads((path/'report.json').read_text())
        cells = report['utilization']['ICESTORM_LC']['used']
        mhz = next(iter(report['fmax'].values()))['achieved']
        wires = sum(len(s.split(';'))//3 for n in m['netnames'].values()
                    if (s:=n['attributes'].get('ROUTING','')).strip())
        regs = sum(int(c['parameters']['DFF_ENABLE'],2) for c in m['cells'].values()
                   if c['type']=='ICESTORM_LC')
        if details:
            return (mode,seed,cells,regs,mhz,wires),m,report
        return (mode,seed,cells,regs,mhz,wires),m if mode=='base' and seed==1 else None


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,rows = corpus(ROOT.parent/'stage352')
    api = build(path)
    with (ROOT/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head mode placement cells regs mhz wires'.split())
        for head in (116,117,118):
            cal = operands(Decoder(api,head),rows,4)
            synth(path,frozen(head,cal)[1])
            design = json.loads((path/'net.json').read_text())
            first,placed = run((design,1,'base'))
            out.writerow([head,*first])
            f.flush()
            jobs = [(design,p,'base') for p in (2,3)]
            for mode in ('alternate','spatial','all'):
                variant = replicate(design,placed,mode)
                jobs.extend((variant,p,mode) for p in (1,2,3))
            for row,_ in pool.map(run,jobs):
                assert row[3]-first[3]=={'base':0,'alternate':8,'spatial':8,'all':24}[row[0]]
                out.writerow([head,*row])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
