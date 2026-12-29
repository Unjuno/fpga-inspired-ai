"""Separate function approximation from input/output format error."""
import sys
import csv
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage89'))
from map_tree import load,lut
from silu import T,trial,table,variant
from block import domains


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    fixed = variant(dense,table('full',0)[0])
    variants = {(m,n):variant(dense,lut(p)) for (m,n),p in load().items()}
    variants['full',0] = fixed
    for n in (32,64,128):
        variants['linear',n] = variant(dense,table('linear',n)[0])
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain mode intervals teacher tokens kl flips peak_logit'.split())
        for domain,bs in domains().items():
            sums = {(key,name):[0.,0,0.] for key in variants for name in ('dense','fixed')}
            count = 0
            for x,_ in bs:
                count += x.numel()
                refs = {}
                for name,m in [('dense',dense),('fixed',fixed)]:
                    logits = m(x).double()
                    a = logits.log_softmax(-1)
                    refs[name] = (logits,a,a.exp(),a.argmax(-1))
                for key,m in variants.items():
                    y = m(x).double()
                    b = y.log_softmax(-1)
                    for name,(logits,a,prob,top) in refs.items():
                        s = sums[key,name]
                        s[0] += float((prob*(a-b)).sum())
                        s[1] += int((top!=b.argmax(-1)).sum())
                        s[2] = max(s[2],float(abs(logits-y).max()))
            for ((mode,n),name),(kl,flips,peak) in sums.items():
                assert kl>=0
                out.writerow([domain,mode,n,name,count,kl/count,flips,peak])
            f.flush()


if __name__=='__main__':
    main()
