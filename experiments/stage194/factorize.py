"""Use two small signed matrices for the residual bank."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage193'))
from compress import T,features,examples,targets,read,restore,residual,evaluate


def int8(x):
    scale = x.abs().max()/127
    return (x/scale).round()*scale


def factors(delta,h,method):
    p = T.eye(96,dtype=T.float64)
    if method=='activation':
        x = h.double()
        p = T.linalg.cholesky(x.T@x/len(h)+1e-5*p)
    u,s,v = T.linalg.svd(delta.double()@p,full_matrices=False)
    a = u*s.sqrt()
    b = (s.sqrt()[:,None]*v)@T.linalg.inv(p)
    assert T.allclose(a@b,delta.double(),atol=1e-8)
    return a.float(),b.float()


def main(seed):
    h,y,test = features()
    rows = [('stage124',test),('stage112',list(examples()))]
    ids,mask = targets(y)
    w = restore(*read(seed,128,4,188))
    delta = residual(seed,4)
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for method in ('weight','activation'):
            a,b = factors(delta,h,method)
            for k in (2,4,8,12,16,32):
                model = w.clone()
                model[ids] += int8(a[:,:k])@int8(b[:k])
                evaluate(out,[seed,method,k,530*k+8],rows,model,mask)
                f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
