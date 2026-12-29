"""Measure output concentration and context sensitivity."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage112'))
from bank_transfer import T,trial,documents


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('input tokens unique_inputs unique_top1 unique_members unique_sets changed1 changed5'.split())
        pooled = {'text':[],'uniform':[]}
        for key,x in documents():
            scores = m(x)
            # Keep the current token, erase all preceding tokens.
            isolated = m(x.flatten()[:,None]).flatten(0,1)
            ids = scores.flatten(0,1).topk(5).indices
            base = isolated.topk(5).indices
            pooled['uniform' if key.startswith('uniform') else 'text'].append((key,x.flatten(),ids,base))
        for group,rows in pooled.items():
            rows.append((group,*[T.cat(c) for c in list(zip(*rows))[1:]]))
            for key,x,ids,base in rows:
                sets = ids.sort().values
                out.writerow([key,len(x),x.unique().numel(),ids[:,0].unique().numel(),
                              ids.unique().numel(),len(sets.unique(dim=0)),int((ids[:,0]!=base[:,0]).sum()),
                              int((sets!=base.sort().values).any(-1).sum())])


if __name__=='__main__':
    main()
