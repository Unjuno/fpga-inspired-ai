"""Transfer 16-entry shared vectors to Stage 112 with a random-wiring control."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage154'))
from tune import T,features,fit,cluster,restore,report,tune
from readout import trial,documents


@T.no_grad()
def examples():
    m = trial.make('A',34101,'eager').eval()
    for key,x in documents():
        if key.startswith('uniform'):
            continue
        h = m.emb(x)
        for b in m.blocks:
            h = b(h)
        yield key,m.norm(h)[:,:-1].reshape(-1,96),x[:,1:].flatten()


def main():
    h,y,_ = features()
    test = list(examples())
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k method input tokens correct flips nll kl'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            report(out,seed,0,'dense',test,w,w)
            c,ids = cluster(h,w,16,'activation')
            rng = T.Generator().manual_seed(157)
            # Independently shuffle assignments, preserving each table's usage histogram.
            shuffled = T.stack([v[T.randperm(len(v),generator=rng)] for v in ids])
            for name,index in [('learned',ids),('shuffled',shuffled)]:
                report(out,seed,16,name+'0',test,w,restore(c,index))
                for epoch,approx in tune(h,w,c,index):
                    if epoch==4:
                        report(out,seed,16,name+'4',test,w,approx)
                f.flush()


if __name__=='__main__':
    main()
