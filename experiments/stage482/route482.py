"""Route the FIFO and folded arithmetic as one circuit."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage481'))
from queue481 import T, Decoder, build, corpus, operands, frozen, prepare, verify, design
from critical469 import run


def measure(job):
    row,_,report = run(job,details=True)
    return (*row,report['utilization']['ICESTORM_RAM']['used'])


@T.inference_mode()
def main(path,root,kinds,builder):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    api = build(path)
    with (root/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head mode placement cells regs mhz wires ram depth cycles'.split())
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            n = prepare(path,operands(dec,test,1,8),order,codes)
            for s,d in [(2,4),(4,6)]:
                for kind in kinds:
                    src = builder(codes,s,d,kind)
                    peak,stalls,cycles = verify(path,src,n,s,d,8)
                    assert peak==d and stalls==0
                    subprocess.run(['yowasp-yosys','-q','-p',
                                    'read_verilog design.v; synth_ice40 -top head -json net.json'],
                                   cwd=path,check=True)
                    net = json.loads((path/'net.json').read_text())
                    jobs = [(net,p,f'{kind}{4//s}') for p in (4,5,6)]
                    for row in pool.map(measure,jobs):
                        out.writerow([head,*row,d,cycles])
                    f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,('shift','ring'),design)
