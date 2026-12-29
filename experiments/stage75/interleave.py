"""Bounded token buffering and static skew for replay traffic."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage74'))
from fifo import simulate,assign,traces,detect


def schedule(n,window,kind):
    token,tile = np.indices((window,12))
    if kind=='serial':
        ids = token*12+tile
    elif kind=='transpose':
        ids = (token*12+tile).T
    elif kind=='skew':
        ids = (token*12+(tile+token)%12).T
    else:
        raise ValueError(kind)
    assert n%window==0
    order = (ids.ravel()[None,:]+np.arange(0,n,window)[:,None]*12).ravel()
    np.testing.assert_array_equal(np.sort(order),np.arange(n*12))
    return order


def main():
    plans = {}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain layer bits policy window kind service capacity tiles events stall cycles'.split())
        for domain,i,t in traces():
            for bits,service in ((15,4),(16,16)):
                _,flags = detect(t,bits)
                for policy in ('native','overlap'):
                    key = i,bits,policy
                    if domain=='cal':
                        plans[key] = assign(flags,8,policy)
                        continue
                    retry = flags[:,plans[key]].reshape(-1,8).any(1)
                    for window in (1,4,8,16):
                        for kind in (('serial',) if window==1 else ('transpose','skew')):
                            order = schedule(len(flags),window,kind)
                            events = np.flatnonzero(retry[order])
                            assert len(events)==retry.sum()
                            for capacity in (1,4,16):
                                _,stall,cycles = simulate(events,len(retry),service,capacity)
                                out.writerow([domain,*key,window,kind,service,capacity,len(retry),
                                              len(events),stall,cycles])
            f.flush()


if __name__=='__main__':
    main()
