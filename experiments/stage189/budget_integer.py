"""Score the routed dictionary family and rare-weighted variants with integer arithmetic."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
for n in (185,186):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from budget_route import T,features,inputs,packed,score,unique,read
from budget import mapping,examples
from split import restore



def main(seed):
    _,y,test = features()
    rare = mapping(y,65,'hot')==64
    transfer = list(examples())
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for budget,factor in [(128,1),(128,4),(128,16),(256,1),(512,1)]:
            c,ids = read(seed,budget,factor,188) if factor>1 else read(seed,budget,'hot')
            w = restore(c,ids)
            _,q,s = packed(c,ids)
            codes,index,*_ = unique(ids[:21])
            for dataset,rows in [('stage124',test),('stage112',transfer)]:
                for key,a,t in rows:
                    correct = pred_rare = hits = flips = 0
                    nll = 0.
                    for x,target in zip(a.split(256),t.split(256)):
                        _,_,v,scale = inputs(x,q,s)
                        z = score(v[:21],codes)[:,index]+score(v[21:],ids[21:])
                        pred = z.argmax(1)
                        correct += int((pred==target).sum())
                        pred_rare += int(rare[pred].sum())
                        hits += int(((pred==target)&rare[target]).sum())
                        flips += int((pred!=(x@w.T).argmax(1)).sum())
                        nll += float(T.nn.functional.cross_entropy(z*scale,target,reduction='sum'))
                    out.writerow([seed,budget,factor,len(codes.T),dataset,key,len(t),correct,
                                  int(rare[t].sum()),pred_rare,hits,nll,flips])
                f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
