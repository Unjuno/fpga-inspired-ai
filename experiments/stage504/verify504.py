"""Verify out-of-order tags and exact sums for every policy."""
from pathlib import Path
import sys
import tempfile
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (498,503):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from jobs503 import run, POLICIES, PROFILES, DEPTHS
from rtl498 import (T, Decoder, build, corpus, operands, frozen, dispatcher, fold,
                    memory, events, TB, simulate)


def design(codes,d,policy):
    src = (ROOT/'jobs.v').read_text().replace('D=16',f'D={d}').replace('POLICY=2',f'POLICY={POLICIES.index(policy)}')
    return dispatcher('revise')+fold(codes,4)+src


@T.inference_mode()
def main(path,root=ROOT,builder=design,policies=POLICIES,model=run):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (root/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head profile seed depth policy cycles jobs'.split())
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            memory(path,dec,order,test)
            for d in DEPTHS:
                for policy in policies:
                    for profile in PROFILES:
                        trace,stats = model(d,profile,41,policy)
                        np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
                        tb = TB.replace('TICKS',str(len(trace))).replace('WIDTH',str((d-1).bit_length()))
                        simulate(path,builder(codes,d,policy),tb)
                        out.writerow([head,profile,41,d,policy,stats[0],64])
                        f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
