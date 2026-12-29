"""Bank-local pruning before global shortlist selection."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage108'))
from shortlist import T,trial,quant
sys.path.insert(0,str(ROOT.parent/'stage85'))
from confirm import documents


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    w = m.emb.weight
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage kind bits size banks depth tokens global_miss local_miss errors'.split())
        for stage,kind,x in documents():
            h = m.emb(x)
            for b in m.blocks:
                h = b(h)
            h = m.norm(h).flatten(0,1)
            ref = (h@w.T).topk(5).indices.sort().values
            for bits,size in ((4,12),(6,8),(8,8)):
                a,_ = quant(h,bits)
                b,s = quant(w,bits)
                scores = (a@b.T)*s.T
                def misses(ids):
                    return ~(ref[:,:,None]==ids[:,None,:]).any(-1).all(-1)
                baseline = misses(scores.topk(size).indices)
                for banks in (8,16,32):
                    v,j = scores.reshape(len(h),-1,banks).topk(5,dim=1)
                    j = j*banks+T.arange(banks)
                    for depth in (1,2,3,4,5):
                        if depth*banks<size:
                            continue
                        ids = j[:,:depth].flatten(1).gather(1,v[:,:depth].flatten(1).topk(size).indices)
                        dots = T.bmm(w[ids],h.unsqueeze(-1)).squeeze(-1)
                        selected = ids.gather(1,dots.topk(5).indices).sort().values
                        err = (selected!=ref).any(-1)
                        out.writerow([stage,kind,bits,size,banks,depth,len(h),int(baseline.sum()),
                                      int(misses(ids).sum()),int(err.sum())])


if __name__=='__main__':
    main()
