"""Train matched four-token lookup networks with a binary bound-set output."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import torch as T
from torch import nn
import torch.nn.functional as F
import numpy as np

ROOT = Path(__file__).resolve().parent
V,W = 2048,64
FIELDS = 'seed split gate mode step domain n params nll acc'.split()


def data(n):
    with np.load(ROOT.parent/f'stage{n}'/'tokens.npz') as a:
        tokens = T.from_numpy(np.concatenate([a[k] for k in a.files]).astype('int64'))
    return tokens.unfold(1,5,1).reshape(-1,5).contiguous()


def gate(x,mode):
    soft = x.sigmoid()
    if mode=='soft':
        return soft
    return (x>=0).float()+(soft-soft.detach())


def pair(a,b):
    return T.stack(((1-a)*(1-b),(1-a)*b,a*(1-b),a*b),-1)


class Net(nn.Module):
    def __init__(self,split,kind,mode):
        super().__init__()
        self.split = [int(i) for i in split]
        self.kind,self.mode = kind,mode
        self.embed = nn.Embedding(V,W)
        self.out = nn.Linear(W,V)
        inner = T.randn(W,4)
        outer = T.randn(W,2,4)*0.5
        if kind=='flat':
            self.table = nn.Parameter(self.expand(inner,outer))
        else:
            self.inner = nn.Parameter(inner)
            self.outer = nn.Parameter(outer)
            if kind=='frozen':
                self.inner.requires_grad_(False)

    def expand(self,inner,outer):
        bit = gate(inner,self.mode).unsqueeze(-1)
        return (1-bit)*outer[:,0:1]+bit*outer[:,1:2]

    def tables(self):
        return self.table if self.kind=='flat' else self.expand(self.inner,self.outer)

    def features(self,x):
        a,b,c,d = gate(self.embed(x[:,self.split]),self.mode).unbind(1)
        left,right = pair(a,b),pair(c,d)
        return ((left.unsqueeze(-1)*self.tables()).sum(2)*right).sum(2)

    def forward(self,x):
        return self.out(self.features(x))


def train(job,steps=400,builder=Net,trainset=None):
    seed,split,kind,mode = job
    assert T.get_num_threads()==1
    T.manual_seed(seed)
    net = builder(split,kind,mode)
    if trainset is None:
        trainset = data(352)
    rng = T.Generator().manual_seed(seed+500)
    opt = T.optim.AdamW(net.parameters(),lr=.025,weight_decay=.01)
    for _ in range(steps):
        batch = trainset[T.randint(len(trainset),(128,),generator=rng)]
        loss = F.cross_entropy(net(batch[:,:4]),batch[:,4])
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return net


@T.no_grad()
def score(net,rows):
    total = hits = 0
    for b in rows.split(512):
        logits = net(b[:,:4])
        total += F.cross_entropy(logits,b[:,4],reduction='sum').item()
        hits += (logits.argmax(1)==b[:,4]).sum().item()
    return total/len(rows),hits/len(rows)


def run(job,builder=Net):
    net = train(job,builder=builder)
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    result = []
    for n in (329,364):
        rows = data(n)
        result.append((*job,400,n,len(rows),params,*score(net,rows)))
    return result


def write(root,jobs,runner=run):
    with (root/'raw.csv').open('w') as f, ProcessPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(FIELDS)
        for rows in pool.map(runner,jobs):
            out.writerows(rows)
            f.flush()


if __name__=='__main__':
    write(ROOT,((s,'0123',g,m) for s in range(201,207)
                for m in ('hard','soft') for g in ('flat','bound','frozen')))
