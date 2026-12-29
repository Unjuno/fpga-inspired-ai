"""Balance bank occupancy and reduce within-bank candidate conflicts."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage108'))
from shortlist import T,trial,quant,domains
sys.path.insert(0,str(ROOT.parent/'stage85'))
from confirm import documents


def assign(graph):
    groups = [[] for _ in range(16)]
    load = np.zeros((2048,16),dtype=np.int64)
    for i in np.argsort(-graph.sum(1),kind='stable'):
        bank = min((j for j in range(16) if len(groups[j])<128),
                   key=lambda j:(load[i,j],len(groups[j]),j))
        groups[bank].append(i)
        load[:,bank] += graph[i]
    result = T.tensor(groups).T.flatten()
    assert T.equal(result.sort().values,T.arange(2048))
    return result


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    w = m.emb.weight
    def hidden(x):
        h = m.emb(x)
        for b in m.blocks:
            h = b(h)
        return m.norm(h).flatten(0,1)

    graph = np.zeros((2048,2048),dtype=np.int64)
    for bs in domains().values():
        for x,_ in bs:
            ids = (hidden(x)@w.T).topk(5).indices.numpy()
            np.add.at(graph,(ids[:,:,None],ids[:,None,:]),1)
    np.fill_diagonal(graph,0)
    layouts = {'stripe':T.arange(2048),'graph':assign(graph)}
    for seed in range(3):
        layouts[f'random{seed}'] = T.randperm(2048,generator=T.Generator().manual_seed(seed))
    b,s = quant(w,6)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage kind layout depth tokens conflicts missing errors'.split())
        for stage,kind,x in documents():
            h = hidden(x)
            ref = (h@w.T).topk(5).indices.sort().values
            a,_ = quant(h,6)
            scores = (a@b.T)*s.T
            for name,p in layouts.items():
                banks = p.argsort()[ref]%16
                peak = (banks[:,:,None]==banks[:,None,:]).sum(-1).amax(-1)
                v,j = scores[:,p].reshape(len(h),128,16).topk(3,dim=1)
                j = p[j*16+T.arange(16)]
                for depth in (1,2,3):
                    ids = j[:,:depth].flatten(1).gather(1,v[:,:depth].flatten(1).topk(8).indices)
                    dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
                    selected = ids.gather(1,dots.topk(5).indices).sort().values
                    missing = ~(ref[:,:,None]==ids[:,None,:]).any(-1).all(-1)
                    assert (missing|(peak<=depth)).all()
                    out.writerow([stage,kind,name,depth,len(h),int((peak>depth).sum()),
                                  int(missing.sum()),int((selected!=ref).any(-1).sum())])


if __name__=='__main__':
    main()
