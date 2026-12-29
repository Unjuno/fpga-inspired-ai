"""Use exact bounds from the frozen centers to choose a common denominator."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage164'))
from align import T,features,read_head,products


def coefficients(q,s,bits,mode):
    limit = (1<<bits)-1
    ratio = s/s.max()
    bound = 127*q.long().abs().sum(2).amax(1).view(24,1,1)
    def trial(d,r):
        m = (ratio*d).round().int()
        return m,int(((bound*m+(1<<(r-1)))>>r).max())
    if mode=='baseline':
        r = bits-1
        m,peak = trial(limit,r)
        return limit,r,m,peak
    if mode=='tight':
        r = bits-2
        lo,hi = 1,limit
        while lo<hi:
            mid = (lo+hi+1)//2
            if trial(mid,r)[1]<32768:
                lo = mid
            else:
                hi = mid-1
        m,peak = trial(lo,r)
        assert peak<32768 and (lo==limit or trial(lo+1,r)[1]>=32768)
        return lo,r,m,peak
    raise ValueError(mode)


def main():
    _,_,test = features()
    q,s,ids = read_head()
    configs = {(b,m):coefficients(q,s,b,m) for b in (6,8,10,12) for m in ('baseline','tight')}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits mode input tokens denominator shift bound observed changed peak_error'.split())
        for key,x,_ in test:
            counts = {k:[0,0,0.] for k in configs}
            for a in x.split(128):
                table,scale,_ = products(a,q,s,'token')
                idx = ids[:,None,:].expand(-1,len(a),-1)
                ref = (table*scale).gather(2,idx).sum(0)
                for k,(d,r,m,bound) in configs.items():
                    scaled = (table*m+(1<<(r-1)))>>r
                    peak = int(scaled.abs().max())
                    assert peak<=bound<32768
                    score = scaled.gather(2,idx).sum(0,dtype=T.int32)
                    error = (ref-score*(scale.amax(0)*(1<<r)/d)).abs()
                    v = counts[k]
                    v[0] = max(v[0],peak)
                    v[1] += int((score.argmax(1)!=ref.argmax(1)).sum())
                    v[2] = max(v[2],float(error.max()))
            for k,(d,r,m,bound) in configs.items():
                out.writerow([*k,key,len(x),d,r,bound,*counts[k]])
            f.flush()


if __name__=='__main__':
    main()
