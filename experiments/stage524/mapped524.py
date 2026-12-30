"""Verify local queue and context multiplexing after iCE40 mapping."""
from pathlib import Path
import csv
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
for n in (502,522):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from credit522 import design, run, POLICIES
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
        out.writerow('depth policy seed cycles changed ram'.split())
        for d in (8,16):
            for policy in POLICIES[2:]:
                trace,stats = run(d,'tail',44,policy)
                ram = simulate(path,design(codes,d,policy),d,trace)
                out.writerow([d,policy,44,stats[0],stats[-1],ram])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
