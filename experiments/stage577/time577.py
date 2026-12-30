"""Rotate three complete top-one paths on matched batches."""
from pathlib import Path
from time import perf_counter_ns
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage576'))
from win576 import Winner, setup, T, data, inplace, policy, CONFIGS


@T.inference_mode()
def main(net,counts):
    model = Winner(counts)
    def predict(x,c,path):
        if path==0:
            p,w = model(x,c)
            return inplace(net,x,p,w,True).argmax(1).numpy()
        return model.predict(net,x,c,path==2)[0]

    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage policy domain repeat n expanded_ns streamed_ns guard_ns flips0 flips1'.split())
        for d in (329,364):
            rows = data(d)[:,:4]
            for st,key in CONFIGS:
                c = policy(st,key)
                for path in range(3):
                    predict(rows[:256],c,path)
                for r in range(3):
                    times = np.zeros(3,dtype=np.int64)
                    flips = np.zeros(2,dtype=np.int64)
                    for i,x in enumerate(rows.split(256)):
                        pred = {}
                        for j in range(3):
                            path = (i+j+r)%3
                            start = perf_counter_ns()
                            pred[path] = predict(x,c,path)
                            times[path] += perf_counter_ns()-start
                        for j in range(2):
                            flips[j] += (pred[j+1]!=pred[0]).sum()
                    out.writerow([st,key,d,r,len(rows),*times,*flips])
                    f.flush()


if __name__=='__main__':
    main(*setup())
