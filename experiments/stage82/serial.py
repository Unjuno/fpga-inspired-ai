"""Time-multiplex the KV write bus with calibration-only lane assignment."""
import csv
from pathlib import Path
import sys
import numpy as np
from scipy.optimize import linear_sum_assignment
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage80'))
from bus import traces,encode,cost


def optimize(x,lanes):
    # Fixed membership per beat, freely permutable byte lanes within beats.
    order = np.arange(x.shape[-1]).reshape(-1,lanes)
    if len(order)==1:
        return order.ravel()
    for i in range(1,len(order)):
        a = x[...,order[i-1]]
        b = x[...,order[i]]
        penalty = np.bitwise_count(a[...,None]^b[...,None,:]).sum((0,1))
        if i==len(order)-1:
            first = x[:,1:,order[0]]
            penalty += np.bitwise_count(first[...,None]^b[:,:-1,None,:]).sum((0,1))
        _,cols = linear_sum_assignment(penalty)
        order[i] = order[i,cols]
    return order.ravel()


def main():
    plans = {}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain layer kind mode lanes order beats plain inverted flags'.split())
        for domain,layer,kind,q,_ in traces():
            for mode in ('twos','gray'):
                x = encode(q,mode)
                for lanes in (4,8,16,48):
                    key = layer,kind,mode,lanes
                    if domain=='cal':
                        plans[key] = optimize(x,lanes)
                    for name,idx in [('native',np.arange(48)),('assigned',plans[key])]:
                        words = x[...,idx].reshape(len(q),-1,lanes,1)
                        restored = words.reshape(q.shape)[...,np.argsort(idx)]
                        np.testing.assert_array_equal(restored,x)
                        plain,inv,flags,n = cost(words)
                        out.writerow([domain,*key,name,n//lanes,plain,inv,flags])
            f.flush()


if __name__=='__main__':
    main()
