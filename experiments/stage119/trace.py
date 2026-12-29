"""Trace FP32 top-five differences after gathered dot products."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage116'))
from readout import T,setup


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input depth offset id dense gathered double dense5 gathered5 double5'.split())
        for seed,w,layouts,test in setup():
            if seed!=116:
                if seed:
                    break
                continue
            p = layouts['refit']
            for key,h,_ in test:
                dense = h@w.T
                ref = dense.topk(5).indices.sort().values
                v,j = dense[:,p].reshape(len(h),128,16).topk(3,dim=1)
                j = p[j*16+T.arange(16)]
                for d in (0,2):
                    ids = (j[:,:d].flatten(1).gather(1,v[:,:d].flatten(1).topk(8).indices)
                           if d else dense.topk(8).indices)
                    dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
                    sel = ids.gather(1,dots.topk(5).indices).sort().values
                    for i in (sel!=ref).any(-1).nonzero().flatten().tolist():
                        exact = w.double()@h[i].double()
                        best = exact.topk(5).indices
                        assert T.isin(ref[i],ids[i]).all()
                        for k,t in enumerate(ids[i].tolist()):
                            out.writerow([seed,key,d,i,t,float(dense[i,t]),float(dots[i,k]),
                                          float(exact[t]),int(t in ref[i]),int(t in sel[i]),int(t in best)])
            break


if __name__=='__main__':
    main()
