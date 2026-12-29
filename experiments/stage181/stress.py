"""Stress the observed absence of shared-prefix winners outside natural text."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage178'))
from split import T,layout,score,inputs
from readout import trial,documents


@T.no_grad()
def cases():
    m = trial.make('A',34101,'eager').eval()
    rng = T.Generator().manual_seed(181)
    for key,x in documents():
        if not key.startswith('uniform'):
            continue
        h = m.emb(x)
        for block in m.blocks:
            h = block(h)
        h = m.norm(h).flatten(0,1)
        yield key,'uniform',h
        yield key,'negated',-h
        yield key,'gaussian',T.randn(h.shape,generator=rng)


def main():
    examples = list(cases())
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input mode tokens multi_wins candidates peak bound_errors'.split())
        for seed in (116,117,118):
            _,ids,q,s,codes,inverse,first,count = layout(seed)
            for key,name,x in examples:
                wins = kept = peak = errors = 0
                for a in x.split(128):
                    _,_,v,_ = inputs(a,q,s)
                    base = score(v[:21],codes)
                    tail = score(v[21:],ids[21:])
                    full = base[:,inverse]+tail
                    best = full.argmax(1)
                    wins += int((count[inverse[best]]>1).sum())
                    upper = sum(v[i,:,:n].amax(1) for i,n in ((21,16),(22,16),(23,8)))
                    top,leader = base.max(1)
                    floor = top+tail.gather(1,first[leader,None]).flatten()
                    mask = (base+upper[:,None]>=floor[:,None])[:,inverse]
                    sizes = mask.sum(1)
                    kept += int(sizes.sum())
                    peak = max(peak,int(sizes.max()))
                    errors += int((full.masked_fill(~mask,-2**30).argmax(1)!=best).sum())
                assert errors==0
                out.writerow([seed,key,name,len(x),wins,kept,peak,errors])
            f.flush()


if __name__=='__main__':
    main()
