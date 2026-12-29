"""Choose power-of-two SiLU interpolation intervals by tree pruning."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage86'))
from silu import T,trial,CODES,REF,evaluate,variant

MAG = np.arange(2049)/128
TRUE = 4096*MAG/(1+np.exp(MAG))
Y = np.rint(TRUE).astype('i8')


def interpolate(a,b):
    return Y[a]+((Y[b]-Y[a])*np.arange(b-a)+(b-a)//2)//(b-a)


def plans(weights,limit):
    def solve(a,b):
        diff = interpolate(a,b)-TRUE[a:b]
        result = {1:(float(weights[a:b]@(diff*diff)),(a,b))}
        if b-a>1:
            mid = (a+b)//2
            left,right = solve(a,mid),solve(mid,b)
            for i,(u,p) in left.items():
                for j,(v,q) in right.items():
                    if i+j<=limit and (i+j not in result or u+v<result[i+j][0]):
                        result[i+j] = u+v,p+q[1:]
        return result
    return solve(0,2048)


def lut(points):
    values = np.concatenate([interpolate(a,b) for a,b in zip(points,points[1:])]+[Y[-1:]])
    return np.maximum(CODES,0)*32-values[abs(CODES)]


@T.no_grad()
def histogram(dense):
    counts = np.zeros(2049)
    def collect(p,args,output):
        a = output.chunk(2,-1)[0]
        idx = (128*a).round().clamp(-2048,2047).abs().long()
        counts[:] += np.bincount(idx.numpy().ravel(),minlength=2049)
    handles = [b.ff.pack.register_forward_hook(collect) for b in dense.blocks]
    for x,_ in T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]:
        dense(x)
    for h in handles:
        h.remove()
    assert counts.sum()==2304*192*3
    return counts


def main():
    dense = trial.make('A',34101,'eager').eval()
    hist = histogram(dense)
    variants = {}
    with (ROOT/'knots.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode intervals max_abs rmse points'.split())
        for mode,w in [('equal',None),('uniform',np.ones(2049)),('train',hist)]:
            options = plans(w,64) if w is not None else {}
            for n in (8,16,32,64):
                points = options[n][1] if options else tuple(range(0,2049,2048//n))
                assert len(points)==n+1 and points[0]==0 and points[-1]==2048
                assert all((b-a)&(b-a-1)==0 and a%(b-a)==0 for a,b in zip(points,points[1:]))
                y = lut(points)
                diff = y/4096-REF
                out.writerow([mode,n,abs(diff).max(),np.sqrt(np.mean(diff**2)),points])
                variants[mode,n] = variant(dense,y)
    evaluate(dense,variants,ROOT/'raw.csv','mode intervals')


if __name__=='__main__':
    main()
