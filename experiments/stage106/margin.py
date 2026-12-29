"""Empirical rank fallback on a second set of repository texts."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage85'))
from confirm import T,trial,documents


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    gain = T.ones_like(m.norm.g) if m.norm.fold else m.norm.g
    w = m.emb.weight
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage kind k threshold tokens changed fallback missed min_bad_gap max_bad_gap'.split())
        for stage,kind,x in documents():
            h = m.emb(x)
            for b in m.blocks:
                h = b(h)
            y = T.nn.functional.linear(m.norm(h),w)
            raw = T.nn.functional.linear(h*gain,w)
            for k in (1,5,10,32):
                # Match the common k+1 selection rule for both calculations.
                ref = y.topk(k+1).indices[...,:k].sort().values
                vals,idx = raw.topk(k+1)
                changed = (ref!=idx[...,:k].sort().values).any(-1)
                gap = (vals[...,k-1]-vals[...,k])/vals[...,0].abs().clamp_min(1e-12)
                bad = gap[changed]
                for threshold in (0.,1e-7,1e-6,1e-5,1e-4):
                    fallback = gap<=threshold
                    out.writerow([stage,kind,k,threshold,x.numel(),int(changed.sum()),
                                  int(fallback.sum()),int((changed&~fallback).sum()),
                                  float(bad.min()) if len(bad) else -1,
                                  float(bad.max()) if len(bad) else -1])


if __name__=='__main__':
    main()
