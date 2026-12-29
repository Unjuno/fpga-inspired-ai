"""Static row pruning from calibration frequencies."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage112'))
from bank_transfer import T,trial,domains,documents


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    w = m.emb.weight
    hist = T.zeros(2048,dtype=T.long)
    for batches in domains().values():
        for x,_ in batches:
            hist += m(x).topk(5).indices.flatten().bincount(minlength=2048)
    order = hist.argsort(descending=True,stable=True)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('input size tokens seen missing changed1 changed5'.split())
        for key,x in documents():
            h = m.emb(x)
            for block in m.blocks:
                h = block(h)
            h = m.norm(h).flatten(0,1)
            ref = (h@w.T).topk(5).indices
            for size in sorted({8,16,24,32,64,128,int((hist>0).sum())}):
                rows = order[:size]
                ids = rows[(h@w[rows].T).topk(5).indices]
                missing = ~T.isin(ref,rows).all(-1)
                out.writerow([key,size,len(h),int((hist>0).sum()),int(missing.sum()),
                              int((ref[:,0]!=ids[:,0]).sum()),
                              int((ref.sort().values!=ids.sort().values).any(-1).sum())])


if __name__=='__main__':
    main()
