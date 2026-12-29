"""Inspect near ties and replay with original projection on selected rows."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage102'))
from rsqrt import T,trial
from block import domains


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    w = m.emb.weight
    gain = T.ones_like(m.norm.g) if m.norm.fold else m.norm.g
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain batch tokens threshold changed fallback missed replay_errors'.split())
        for domain,bs in domains().items():
            for i,(x,_) in enumerate(bs):
                h = m.emb(x)
                for b in m.blocks:
                    h = b(h)
                ref = T.nn.functional.linear(m.norm(h),w).topk(6).indices[...,:5].sort().values
                raw = T.nn.functional.linear(h*gain,w)
                vals,idx = raw.topk(6)
                changed = (ref!=idx[...,:5].sort().values).any(-1)
                gap = (vals[...,4]-vals[...,5])/vals[...,0].abs().clamp_min(1e-12)
                for threshold in (0.,1e-7,1e-6,1e-5,1e-4):
                    retry = gap<=threshold
                    errors = 0
                    if retry.any():
                        new = T.nn.functional.linear(m.norm(h[retry]),w)
                        selected = new.topk(6).indices[:,:5].sort().values
                        errors = int((selected!=ref[retry]).any(-1).sum())
                    out.writerow([domain,i,x.numel(),threshold,int(changed.sum()),int(retry.sum()),
                                  int((changed&~retry).sum()),errors])


if __name__=='__main__':
    main()
