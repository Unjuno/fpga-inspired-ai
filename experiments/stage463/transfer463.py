"""Rotate held-out routes and compare single versus pooled routing proxies."""
from pathlib import Path
import sys
import csv
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage462'))
from weighted462 import (T, Decoder, build, corpus, operands, frozen, weights,
                         candidates, optimize, replay)


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed block target fit wires schedule'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            cal = operands(dec,train,4)
            _,codes = frozen(seed,cal)
            words = candidates(cal,codes)
            routes = {i:weights(seed,i,'wires') for i in (1,2,3)}
            fits = {str(i):w for i,w in routes.items()}
            fits.update({f'{i}{j}':routes[i]+routes[j] for i,j in ((1,2),(1,3),(2,3))})
            orders = {}
            for name,w in fits.items():
                order,cost = optimize(words,w)
                assert replay(cal,order,codes)@w==cost
                orders[name]=order
            for block in (1,3,4,5):
                data = operands(dec,test,block,512)
                for name,order in orders.items():
                    counts = replay(data,order,codes)
                    for target,w in routes.items():
                        if len(name)==2 and str(target) in name:
                            continue
                        out.writerow([seed,block,target,name,counts@w,''.join(map(str,order.flatten()))])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
