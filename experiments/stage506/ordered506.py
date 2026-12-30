"""Bound outstanding jobs and restore dispatch order on result delivery."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage504'))
from verify504 import (T, Decoder, build, corpus, operands, frozen, design, run,
                       memory, events, simulate, TB)
from jobs503 import SEEDS

LIMITS = (2,4,8)


def ordered(codes,d,limit):
    assert limit in LIMITS
    src = design(codes,d,'skip')
    prefix,body = src.split('module windowed')
    body = body.replace('output reg [9:0] tag','output [9:0] tag')
    body = body.replace('wire service=!writing','wire credit;\nwire service=credit && !writing')
    body = body.replace('ready,unused,result,sums','ready,unused,raw_valid,raw_sums')
    body = body.replace('tag<=','raw_tag<=')
    extra = (ROOT/'order.v').read_text().replace('LIMIT',str(limit)).replace('wire credit=', 'assign credit=')
    return prefix+'module windowed'+body.replace('head engine(',extra+'\nhead engine(')


def restore(trace):
    saved = set()
    expected = 0
    for event in trace:
        job = event[-1]
        if job>=0:
            saved.add(job)
        nxt = (expected%2)*512+expected//2
        fire = nxt in saved
        if fire:
            saved.remove(nxt)
            expected += 1
        yield (*event[:-1],nxt if fire else -1)
    assert expected==64 and not saved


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
        out.writerow('profile seed limit cycles bypass peak changed'.split())
        for limit in LIMITS:
            src = ordered(codes,16,limit)
            for profile in ('jitter','tail'):
                for seed in SEEDS:
                    trace,stats = run(16,profile,seed,'skip',limit=limit)
                    np.savetxt(path/'events.hex',list(events(restore(trace))),fmt='%012x')
                    tb = TB.replace('TICKS',str(len(trace))).replace('WIDTH','4')
                    simulate(path,src,tb)
                    out.writerow([profile,seed,limit,stats[0],*stats[2:]])
                    f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
