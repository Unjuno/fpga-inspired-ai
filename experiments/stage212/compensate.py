"""Reassign coefficient codes using the empirical covariance of integer projections."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage210'))
from codes import T,compress,evaluate


def activations(x):
    return (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()


def compensate(qa,qb,h,policy):
    restored,lut,codes = compress(qa,policy)
    p = (activations(h)@qb.T).double()
    gram = p.T@p
    diff = (restored-qa).double()
    def error():
        return float(((diff@gram)*diff).sum())
    initial = error()
    for _ in range(12):
        before = codes.clone()
        for j in range(12):
            offset = lut[None,:].double()-qa[:,j,None]-diff[:,j,None]
            cost = offset*(2*(diff@gram[:,j])[:,None]+gram[j,j]*offset)
            codes[:,j] = cost.argmin(1)
            diff[:,j] = lut[codes[:,j]]-qa[:,j]
        if T.equal(before,codes):
            break
    assert error()<=initial+1
    return lut[codes],lut,codes,error()/initial


if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT,compensate)
