"""Compare shared suffix reconstruction and fused score accumulation for top-one."""
from pathlib import Path
from time import perf_counter_ns
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage579'))
from chain579 import Chain, Winner, setup, T, data, policy, CONFIGS


@T.inference_mode()
def main(net,counts,root=ROOT,replay=False):
    old,shared = Winner(counts),Chain(counts)
    def predict(path,x,c):
        if path==0:
            return old.predict(net,x,c,True)
        shared.mode = 3 if replay and path==2 else path-1
        return shared.predict(net,x,c,True)
    with (root/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(('stage policy domain repeat n skip flat_ns exact_ns scaled_ns fused_ns '
                      'exact_flips scaled_flips fused_flips hits').replace(
                          'scaled','replay' if replay else 'scaled').split())
        for d in (329,364):
            rows = data(d)
            for st,key in CONFIGS:
                c = policy(st,key)
                for k in range(4):
                    predict(k,rows[:256,:4],c)
                for r in range(4):
                    times = np.zeros(4,dtype=np.int64)
                    flips = np.zeros(3,dtype=np.int64)
                    skip = hits = 0
                    for i,b in enumerate(rows.split(256)):
                        x = b[:,:4]
                        results = {}
                        for j in range(4):
                            k = (i+j+r)%4
                            start = perf_counter_ns()
                            results[k] = predict(k,x,c)
                            times[k] += perf_counter_ns()-start
                        ref,n = results[0]
                        skip += n
                        hits += int((ref==b[:,4].numpy()).sum())
                        for k in (1,2,3):
                            assert n==results[k][1]
                            flips[k-1] += int((ref!=results[k][0]).sum())
                    out.writerow([st,key,d,r,len(rows),skip,*times,*flips,hits])
                    f.flush()


if __name__=='__main__':
    main(*setup())
