"""Transfer the fixed Stage 111 layout to new texts and stress inputs."""
from pathlib import Path
import csv
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage110'))
from place import T,trial,quant,domains,assign


def documents():
    with np.load(ROOT/'tokens.npz',allow_pickle=False) as data:
        for key in data.files:
            yield key,T.tensor(data[key],dtype=T.long)
    rng = T.Generator().manual_seed(112)
    for i in range(10):
        yield f'uniform_{i}',T.randint(2048,(32,96),generator=rng)


def inputs():
    m = trial.make('A',34101,'eager').eval()
    w = m.emb.weight
    b,s = quant(w,6)

    def project(x):
        h = m.emb(x)
        for block in m.blocks:
            h = block(h)
        h = m.norm(h).flatten(0,1)
        a,_ = quant(h,6)
        return h,(a@b.T)*s.T

    graph = np.zeros((2048,2048),dtype=np.int64)
    for bs in domains().values():
        for x,_ in bs:
            ids = project(x)[1].topk(16).indices[:,:6].numpy()
            np.add.at(graph,(ids[:,:,None],ids[:,None,:]),1)
    np.fill_diagonal(graph,0)
    layouts = {'graph':assign(graph),'stripe':T.arange(2048)}
    for key,x in documents():
        h,scores = project(x)
        ref = (h@w.T).topk(5).indices.sort().values
        for name,p in layouts.items():
            v,j = scores[:,p].reshape(len(h),128,16).topk(3,dim=1)
            yield key,name,h,w,ref,v,p[j*16+T.arange(16)],scores


def errors(h,w,ref,ids):
    dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
    selected = ids.gather(1,dots.topk(5).indices).sort().values
    missing = ~(ref[:,:,None]==ids[:,None,:]).any(-1).all(-1)
    return int(missing.sum()),int((selected!=ref).any(-1).sum())


@T.no_grad()
def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('input layout depth tokens missing errors'.split())
        for key,name,h,w,ref,v,j,scores in inputs():
            for d in (1,2,3):
                ids = j[:,:d].flatten(1).gather(1,v[:,:d].flatten(1).topk(8).indices)
                out.writerow([key,name,d,len(h),*errors(h,w,ref,ids)])
            if name=='graph':
                out.writerow([key,'global',0,len(h),*errors(h,w,ref,scores.topk(8).indices)])


if __name__=='__main__':
    main()
