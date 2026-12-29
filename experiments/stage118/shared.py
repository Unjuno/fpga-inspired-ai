"""Share a single physical layout across multiple heads."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage116'))
from readout import T,assign,coarse,setup,errors,trial,domains


def main():
    m = trial.make('A',34101,'eager').eval()
    with T.no_grad():
        features = []
        for bs in domains().values():
            for x,_ in bs:
                h = m.emb(x)
                for block in m.blocks:
                    h = block(h)
                features.append(m.norm(h).flatten(0,1))
    models = list(setup())
    graph = np.zeros((2048,2048),dtype=np.int64)
    layouts = {}
    for seed,w,_,_ in models:
        for h in features:
            ids = coarse(h,w).topk(16).indices[:,:6].numpy()
            np.add.at(graph,(ids[:,:,None],ids[:,None,:]),1)
        np.fill_diagonal(graph,0)
        if seed in (116,118):
            layouts[seed] = assign(graph)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input through depth tokens missing errors'.split())
        for seed,w,_,test in models:
            for key,h,_ in test:
                ref = (h@w.T).topk(5).indices.sort().values
                scores = coarse(h,w)
                for through,p in layouts.items():
                    v,j = scores[:,p].reshape(len(h),128,16).topk(2,dim=1)
                    j = p[j*16+T.arange(16)]
                    for d in (1,2):
                        ids = j[:,:d].flatten(1).gather(1,v[:,:d].flatten(1).topk(8).indices)
                        out.writerow([seed,key,through,d,len(h),*errors(h,w,ref,ids)])


if __name__=='__main__':
    main()
