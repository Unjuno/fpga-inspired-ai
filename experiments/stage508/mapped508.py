"""Verify output reordering with the inferred iCE40 memory implementations."""
from pathlib import Path
import sys
import tempfile
import csv

ROOT = Path(__file__).resolve().parent
for n in (502,506):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from ordered506 import (T, Decoder, build, corpus, operands, frozen, memory, run,
                        restore, ordered, LIMITS)
from gate502 import simulate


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
        out.writerow('limit seed cycles peak ram'.split())
        for limit in LIMITS:
            trace,stats = run(16,'tail',42,'skip',limit=limit)
            ram = simulate(path,ordered(codes,16,limit),16,list(restore(trace)))
            out.writerow([limit,42,stats[0],stats[3],ram])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
