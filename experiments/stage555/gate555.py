"""Replay mapped reversible credit controllers across alternating phases."""
from pathlib import Path
import csv
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
for n in (502,554):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from rtl554 import design, trial, POLICIES, cases
from gate502 import T, Decoder, build, corpus, operands, frozen, memory, simulate


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    order,codes = frozen(116,operands(dec,train,4))
    memory(path,dec,order,test)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('policy span pair seed cycles closed ram'.split())
        for m in POLICIES:
            _,t,k,s,count = max((r for r in cases() if r[0]==m),key=lambda r:r[-1])
            trace,_ = trial(m,100,k,s,t)
            ram = simulate(path,design(codes,16,m),16,trace)
            out.writerow([m,t,k,s,len(trace),count,ram])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
