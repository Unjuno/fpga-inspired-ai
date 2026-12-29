"""Share 21 group sums and reconstruct the three ID-dependent terms."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage177'))
from test_heads import T,read_reserved,unique,packed,restore
from quantized import features,inputs


def score(values,ids):
    return values.gather(2,ids[:,None,:].expand(-1,values.size(1),-1)).sum(0,dtype=T.int32)


def layout(seed):
    c,ids = read_reserved(seed)
    _,q,s = packed(c,ids)
    codes,inverse,first,count = unique(ids[:21])
    return c,ids,q,s,codes,inverse,first,count


def main():
    _,_,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input classes largest lookups tokens correct flips nll mismatches'.split())
        for seed in (116,117,118):
            c,ids,q,s,codes,inverse,first,count = layout(seed)
            w = restore(c,ids)
            for key,x,y in test:
                correct = flips = errors = 0
                nll = 0.
                for a,t in zip(x.split(128),y.split(128)):
                    _,_,v,scale = inputs(a,q,s)
                    full = score(v,ids)
                    shared = score(v[:21],codes)
                    tail = score(v[21:],ids[21:])
                    total = shared[:,inverse]+tail
                    errors += int((total!=full).sum())
                    top = total.argmax(1)
                    correct += int((top==t).sum())
                    flips += int((top!=(a@w.T).argmax(1)).sum())
                    nll -= float((total*scale).log_softmax(1).gather(1,t[:,None]).double().sum())
                assert errors==0
                out.writerow([seed,key,len(first),int(count.max()),21*len(first)+3*2048,len(x),
                              correct,flips,nll,errors])
            f.flush()


if __name__=='__main__':
    main()
