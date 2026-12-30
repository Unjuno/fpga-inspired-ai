"""Compare greedy self-fed histories with and without a cap on cache streaks."""
from pathlib import Path
import csv
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage220'))
from ways import T,replay,predict
from history import lookup
from readout import trial


def candidate(row,mode):
    if mode=='base':
        return -1
    # Supply a dummy target so only the prior observed tokens affect this lookup.
    tokens = row[1:]+[0]
    if mode=='single':
        return list(lookup(tokens,2,256))[-1][0]
    return list(replay(tokens,((3,128),(2,128)),2,'fifo'))[-1]


@T.no_grad()
def main():
    model = trial.make('A',34101,'eager').eval()
    with np.load(ROOT.parent/'stage124/tokens.npz',allow_pickle=False) as archive:
        keys = archive.files
        truth = T.tensor(np.stack([archive[k][0] for k in keys]),dtype=T.long)
    assert truth.shape==(24,96)
    def hidden(x):
        h = model.emb(x)
        for block in model.blocks:
            h = block(h)
        return model.norm(h)
    first = hidden(truth[:,:64])[:,-1]
    assert T.allclose(first,hidden(truth)[:,63],atol=1e-4,rtol=1e-4)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed mode input tokens correct prefix hits overrides unique repeat4 longest_run'.split())
        for seed in (116,117,118):
            for mode in ('base','single','tiers','cap2'):
                x = truth[:,:64].clone()
                streak = T.zeros(len(x),dtype=T.long)
                hits = T.zeros_like(streak)
                changes = T.zeros_like(streak)
                for _ in range(32):
                    base = next(predict(hidden(x)[:,-1],seed))
                    alt = T.tensor([candidate(row,mode) for row in x.tolist()])
                    take = alt>=0
                    if mode=='cap2':
                        take &= streak<2
                    hits += take
                    changes += take & (alt!=base)
                    streak = (streak+1)*take
                    x = T.cat([x,T.where(take,alt,base)[:,None]],1)
                for i,key in enumerate(keys):
                    seq = x[i,64:].tolist()
                    correct = x[i,64:]==truth[i,64:]
                    grams = set(tuple(seq[j:j+4]) for j in range(29))
                    longest = run = 1
                    for a,b in zip(seq,seq[1:]):
                        run = run+1 if a==b else 1
                        longest = max(longest,run)
                    out.writerow([seed,mode,key,32,int(correct.sum()),int(correct.cumprod(0).sum()),
                                  int(hits[i]),int(changes[i]),len(set(seq)),29-len(grams),longest])
                f.flush()


if __name__=='__main__':
    main()
