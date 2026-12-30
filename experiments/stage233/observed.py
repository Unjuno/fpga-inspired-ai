"""Score the same cache gates when feedback is the actual previous token."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
for n in (231,232):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from check_conf import T,features,datasets,reference
from history import predict
from ways import replay


def main():
    _,_,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('dataset seed mode tokens baseline accepted cache_correct hits lost correct cycles'.split())
        for dataset,x,t in datasets(test):
            x = x.view(-1,95,96)[:,63:].reshape(-1,96)
            target = t.view(-1,95)[:,63:].flatten()
            base = {s:T.cat(list(predict(x,s))) for s in (116,117,118)}
            for mode in ('live','global','local','frozen_global','frozen_local'):
                if mode=='live':
                    alt = T.tensor([v for row in t.view(-1,95).tolist()
                                    for v in replay(row,((3,128),(2,128)),2,'fifo')])
                else:
                    alt = reference(t,mode)
                alt = alt.view(-1,95)[:,63:].flatten()
                take = alt>=0
                cycles = 4*len(target)+3336*int((~take).sum())
                for seed,pred in base.items():
                    hit = pred==target
                    final = T.where(take,alt,pred)==target
                    out.writerow([dataset,seed,mode,len(target),int(hit.sum()),int(take.sum()),
                                  int((alt==target).sum()),int((final&~hit).sum()),
                                  int((hit&~final).sum()),int(final.sum()),cycles])
                f.flush()


if __name__=='__main__':
    main()
