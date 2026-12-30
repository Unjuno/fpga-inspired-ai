"""Use more of the same RAM blocks for long bursts."""
from pathlib import Path
import csv
import sys
import tempfile
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage483'))
from bram483 import bram
from route482 import measure
from queue481 import T, Decoder, build, corpus, operands, frozen, prepare, verify


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    order,codes = frozen(116,operands(dec,train,4))
    n = prepare(path,operands(dec,test,1,8),order,codes)
    with (ROOT/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode placement cells regs mhz wires ram depth peak stalls cycles'.split())
        for s,shallow in ((2,4),(4,6)):
            for d in (shallow,shallow*8):
                src = bram(codes,s,d,'implicit')
                stats = verify(path,src,n,s,d,64)
                assert stats[0]==d and (stats[1]==0)==(d!=shallow)
                subprocess.run(['yowasp-yosys','-q','-p',
                                'read_verilog design.v; synth_ice40 -top head -json net.json'],
                               cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())
                jobs = [(net,p,f'implicit{4//s}') for p in (4,5,6)]
                for row in pool.map(measure,jobs):
                    out.writerow([*row,d,*stats])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
