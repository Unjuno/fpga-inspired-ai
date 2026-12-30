"""Train a fixed number of shared prefix routes with an independent ID tail."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage177'))
from reserve import T,features,examples,encode
from direct import assignments,init


def mapping(y,budget,policy):
    rank = y.bincount(minlength=2048).argsort(descending=True,stable=True).argsort()
    if policy=='modulo':
        return T.arange(2048)%budget
    if policy=='hot':
        return rank.clamp_max(budget-1)
    if policy=='split':
        half = budget//2
        return T.where(rank<half,rank,half+rank%half)
    raise ValueError(policy)


def train(h,y,seed,index,budget,weight=None):
    c,rng = init(seed)
    base = assignments(seed,'balanced')[:21,:budget]
    logits = T.nn.Parameter(T.nn.functional.one_hot(base,16).float()*0.1)
    opt = T.optim.AdamW([{'params':[c],'lr':0.01},{'params':[logits],'lr':0.03}])
    x = T.arange(2048)
    fixed = T.stack([x&15,(x>>4)&15,x>>8])
    for epoch in range(10):
        for ix in T.randperm(len(y),generator=rng).split(512):
            if epoch<8:
                prefix = (logits/0.5).softmax(-1)@c[:21]
            if epoch>=4:
                ids = logits.detach().argmax(-1)
                hard = c[:21].gather(1,ids[:,:,None].expand(-1,-1,4))
                prefix = hard.detach()+(prefix-prefix.detach()) if epoch<8 else hard
            tail = c[21:].gather(1,fixed[:,:,None].expand(-1,-1,4))
            w = T.cat([prefix[:,index],tail]).transpose(0,1).reshape(2048,96)
            loss = T.nn.functional.cross_entropy(h[ix]@w.T,y[ix],weight=weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return c.detach(),T.cat([ids[:,index],fixed])


def main(seed):
    h,y,test = features()
    transfer = list(examples())
    from direct import restore
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for budget in (128,256,512):
            for policy in ('hot','split','modulo'):
                index = mapping(y,budget,policy)
                c,ids = train(h,y,seed,index,budget)
                n = len(ids[:21].T.unique(dim=0))
                assert n<=budget and len(ids.T.unique(dim=0))==2048
                w = restore(c,ids)
                buf = c.numpy().astype('<f4').tobytes()+encode(ids[:21],4)
                (ROOT/f'{seed}_{budget}_{policy}.bin').write_bytes(buf)
                for dataset,rows in [('stage124',test),('stage112',transfer)]:
                    for key,a,t in rows:
                        z = a@w.T
                        out.writerow([seed,budget,policy,n,7*n+2048,dataset,key,len(t),
                                      int((z.argmax(1)==t).sum()),float(T.nn.functional.cross_entropy(z,t,reduction='sum'))])
                f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
