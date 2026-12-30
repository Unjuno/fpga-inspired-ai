"""Measure physical-slot accumulator changes and compare with trace replay."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage478'))
from banks478 import variants as banks
from fold477 import (T, Decoder, build, corpus, operands, frozen, variants, verify, TB)
from combined458 import streams

BENCH = (TB.replace('integer pause_until','reg [59:0] prev; integer toggles=0; integer pause_until')
         .replace('        clk=1;','        prev=sums; clk=1;')
         .replace('        if(i==accepted','''        prev=prev^sums;
        if((^prev)===1'bx) $fatal(1,"unknown accumulator");
        toggles=toggles+$countones(prev);
        if(i==accepted''')
         .replace('    fd=$fopen("cycles"', '''    fd=$fopen("flips","w"); $fdisplay(fd,"%d",toggles); $fclose(fd);
    fd=$fopen("cycles"'''))


def replay(data,order,slots,rotate):
    x,b = streams(*data[:2],order)
    values = (x[:,None]*b).reshape(-1,4,4).cumsum(1).reshape(-1,slots,4//slots)
    prev = np.zeros_like(values[0])
    flips = 0
    for word in values:
        for i,part in enumerate(word):
            now = np.roll(prev,-1,axis=0) if rotate else prev.copy()
            now[-1 if rotate else i] = part
            flips += int(np.bitwise_count((now^prev)&32767).sum())
            prev = now
    return flips


@T.inference_mode()
def main(path):
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head mode slots cycles flips'.split())
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            data = operands(dec,test,1,8)
            for mode,src,latency in variants(codes)+banks(codes):
                slots = 4//int(mode[-1])
                cycles = verify(path,src,data,order,codes,slots,latency,0,BENCH)
                flips = int((path/'flips').read_text())
                assert flips==replay(data,order,slots,mode.startswith('p'))
                out.writerow([head,mode,slots,cycles,flips])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
