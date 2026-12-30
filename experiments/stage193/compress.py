"""Approximate the Stage 192 exception matrix with sparse or shared weights."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage192'))
from exception import T,targets,features,examples,read,restore,evaluate


def residual(seed,factor):
    buf = (ROOT.parent/f'stage192/{seed}_{factor}.bin').read_bytes()
    return T.from_numpy(np.frombuffer(buf,dtype='<f4').copy()).reshape(434,96)


def approximate(delta,seed):
    scale = delta.abs().max()/127
    q = (delta/scale).round()
    yield 'int8',4+q.numel(),q*scale
    rng = T.Generator().manual_seed(seed+19300)
    for k in (4,8,16):
        for method,order in [('random',T.rand(delta.shape,generator=rng)),('magnitude',delta.abs())]:
            ix = order.topk(k,dim=1).indices
            values = T.zeros_like(q).scatter_(1,ix,q.gather(1,ix))
            yield method+str(k),4+2*k*len(delta),values*scale
    for width in (4,8,16):
        groups = 96//width
        x = delta.reshape(-1,groups,width).transpose(0,1)
        c = x[:,T.randperm(len(delta),generator=rng)[:16]].clone()
        for _ in range(12):
            index = T.cdist(x,c).argmin(2)
            assignment = T.nn.functional.one_hot(index,16).float().transpose(1,2)
            count = assignment.sum(2,keepdim=True)
            c = T.where(count>0,(assignment@x)/count.clamp_min(1),c)
        scale = c.abs().max()/127
        c = (c/scale).round()*scale
        index = T.cdist(x,c).argmin(2)
        v = c.gather(1,index[:,:,None].expand(-1,-1,width))
        yield 'pq'+str(width),4+c.numel()+index.numel()//2,v.transpose(0,1).reshape_as(delta)


def main(seed):
    _,y,test = features()
    rows = [('stage124',test),('stage112',list(examples()))]
    ids,mask = targets(y)
    w = restore(*read(seed,128,4,188))
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for method,size,delta in approximate(residual(seed,4),seed):
            model = w.clone()
            model[ids] += delta
            evaluate(out,[seed,method,size],rows,model,mask)
            f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
