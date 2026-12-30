"""Only the final read in each four-beat group needs its job identifier."""
from pathlib import Path
import sys
import tempfile
import csv
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage499'))
from route499 import main as route
from rtl498 import (T, Decoder, build, corpus, operands, frozen, memory, model, design,
                    events, TB, simulate)

DEPTHS = (4,8,16)


def compact(codes,d):
    assert d in DEPTHS
    src = design(codes,d)
    return (src.replace('reg [11:0] meta[0:D-1];','reg [9:0] ids[0:D/4-1];')
            .replace('wire [11:0] front=meta[rd];','wire [11:0] front={ids[rd>>2],rd[1:0]};')
            .replace('meta[wr]<=address;', 'if(beat==3) ids[wr>>2]<=current;'))


@T.inference_mode()
def check(path):
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    order,codes = frozen(116,operands(dec,train,4))
    memory(path,dec,order,test)
    with (ROOT/'checks.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth profile period policy cycles'.split())
        for d in DEPTHS:
            for profile in ('jitter','tail'):
                for period in (1,4):
                    for policy in ('ordered','due','oldest'):
                        trace,stats = model(d,profile,41,policy=policy,period=period)
                        np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
                        tb = TB.replace('TICKS',str(len(trace))).replace('WIDTH',str((d-1).bit_length()))
                        simulate(path,compact(codes,d),tb)
                        out.writerow([d,profile,period,policy,stats[0]])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        check(Path(tmp))
    with tempfile.TemporaryDirectory() as tmp:
        route(Path(tmp),ROOT,compact,DEPTHS)
