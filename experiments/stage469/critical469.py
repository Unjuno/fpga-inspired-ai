"""Use the first placement critical launch to select register replication."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import re
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage464'))
from replicate464 import T, Decoder, build, corpus, operands, frozen, synth, run, replicate

HEADER = 'head mode placement cells regs mhz wires source sink route_ns delay_ns'.split()


def critical(job):
    row,m,report = run(job,details=True)
    path, = [r['path'] for r in report['critical_paths'] if r['from']==r['to'] and r['from']!='<async>']
    delay = sum(x['delay'] for x in path)
    assert abs(delay-1000/row[4])<1e-4
    route = sum(x['delay'] for x in path if x['type']=='routing')
    return (*row,path[0]['from']['cell'],path[-1]['to']['cell'],route,delay),m


def measure(job):
    return critical(job)[0]


def launch(design,source):
    name = source.removesuffix('_DFFLC')
    n = design['modules']['head']
    q, = n['cells'][name]['connections']['Q']
    if q in n['netnames']['bus']['bits']:
        return -1,'bus',n['netnames']['bus']['bits'].index(q)
    for k,v in n['netnames'].items():
        match = re.fullmatch(r'mac.lane\[(\d)\]\.([ab])',k)
        if match and q in v['bits']:
            return int(match[1]),match[2],v['bits'].index(q)
    raise ValueError(source)


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,rows = corpus(ROOT.parent/'stage352')
    api = build(path)
    with (ROOT/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER+['lane','operand','bit'])
        for head in (116,117,118):
            synth(path,frozen(head,operands(Decoder(api,head),rows,4))[1])
            design = json.loads((path/'net.json').read_text())
            first,placed = critical((design,1,'base'))
            lane,operand,bit = launch(design,first[6])
            out.writerow([head,*first,lane,operand,bit])
            f.flush()
            jobs = [(design,p,'base') for p in (2,3)]
            for mode,lanes in [('single',[lane]),('mirror',range(4))]:
                if operand=='bus' and mode=='mirror':
                    continue
                variant = replicate(design,placed,'spatial',{(i,bit) for i in lanes},operand)
                jobs.extend((variant,p,mode) for p in (1,2,3))
            for row in pool.map(measure,jobs):
                assert row[3]-first[3]=={'base':0,'single':1,'mirror':4}[row[0]]
                out.writerow([head,*row,lane,operand,bit])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
