"""Measure reuse and recalibration of fixed-width parity maps after scheduling."""
import csv
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage451'))
from link451 import T, Decoder, corpus, build, WIDTHS, pack
from code450 import table
from vectors445 import streams, operands


def schedule(seed):
    with (ROOT.parent/'stage447/orders.csv').open() as f:
        return np.array([[int(r[k]) for k in 'abcd'] for r in csv.DictReader(f)
                         if int(r['seed'])==seed and r['order']=='joint'])


def fields(data,order):
    a,b = streams(*data[:2],order)
    return [a & 255, *(b.T & 63)]


def changes(x):
    return int(np.bitwise_count(x ^ np.r_[0,x[:-1]]).sum())


def variants(seed,train):
    joint = schedule(seed)
    for name,order in [('identity',None),('joint',joint)]:
        for mode in ('binary','xor2','full'):
            for fit in (['identity','joint'] if name=='joint' and mode!='binary' else ['identity']):
                cal = fields(train,joint if fit=='joint' else None)
                codes = [table(w,mode,x) for w,x in zip(WIDTHS,cal)]
                yield f'{name}_{mode}_{fit}',order,codes


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed block variant beats activation weights total'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            calibration = operands(dec,train,4)
            tests = {b:operands(dec,test,b) for b in (0,2)}
            for name,order,codes in variants(seed,calibration):
                for block,data in tests.items():
                    xs = fields(data,order)
                    ys = [c[x] for c,x in zip(codes,xs)]
                    assert all(np.array_equal(np.argsort(c)[y],x)
                               for c,x,y in zip(codes,xs,ys))
                    out.writerow([seed,block,name,len(xs[0]),changes(ys[0]),
                                  sum(map(changes,ys[1:])),changes(pack(ys))])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
