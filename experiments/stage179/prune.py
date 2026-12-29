"""Exact top-one candidate screening via suffix score bounds."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage178'))
from split import T,features,layout,inputs,score


def main():
    _,_,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input rule tokens classes kept_classes candidates peak errors'.split())
        for seed in (116,117,118):
            _,ids,q,s,codes,inverse,first,count = layout(seed)
            for key,x,_ in test:
                stats = {k:[0]*4 for k in ('range','leader','singletons')}
                for a in x.split(128):
                    _,_,v,_ = inputs(a,q,s)
                    base = score(v[:21],codes)
                    tail = score(v[21:],ids[21:])
                    full = base[:,inverse]+tail
                    best = full.argmax(1)
                    high = sum(v[i,:,:n].amax(1) for i,n in ((21,16),(22,16),(23,8)))
                    low = sum(v[i,:,:n].amin(1) for i,n in ((21,16),(22,16),(23,8)))
                    top,leader = base.max(1)
                    exact = top+tail.gather(1,first[leader,None]).flatten()
                    single = (base[:,count==1]+tail[:,first[count==1]]).amax(1)
                    for name,bound in [('range',top+low),('leader',exact),
                                       ('singletons',T.maximum(single,exact))]:
                        keep = base+high[:,None]>=bound[:,None]
                        mask = keep[:,inverse]
                        pred = full.masked_fill(~mask,-2**30).argmax(1)
                        sizes = mask.sum(1)
                        z = stats[name]
                        z[0] += int(keep.sum())
                        z[1] += int(sizes.sum())
                        z[2] = max(z[2],int(sizes.max()))
                        z[3] += int((pred!=best).sum())
                for name,z in stats.items():
                    assert z[3]==0
                    out.writerow([seed,key,name,len(x),len(count),*z])
            f.flush()


if __name__=='__main__':
    main()
