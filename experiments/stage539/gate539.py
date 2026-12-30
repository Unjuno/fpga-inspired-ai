"""Verify local queue and context multiplexing after iCE40 mapping."""
from pathlib import Path
import csv
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
for n in (502,537):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from hold537 import design, trial, MODES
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
        out.writerow('depth policy seed cycles released ram'.split())
        for d in (16,):
            for policy in MODES:
                trace,stats = trial(policy,100,1280,'even',99,4)
                ram = simulate(path,design(codes,d,policy),d,trace)
                out.writerow([d,policy,99,stats[0],stats[4],ram])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
