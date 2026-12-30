"""Keep 256 total entries, varying associativity, replacement and context lengths."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage215'))
from history import T,features,targets,datasets,predict


def replay(tokens,layout,ways,policy):
    banks = [{} for _ in layout]
    for i,actual in enumerate(tokens):
        choice = -1
        for table,(k,n) in zip(banks,layout):
            if i<k:
                continue
            key = tuple(tokens[i-k:i])
            address = sum(v<<(3*j) for j,v in enumerate(key))%(n//ways)
            entries = table.setdefault(address,{})
            if key in entries:
                value = entries[key]
                if choice<0:
                    choice = value
                if policy=='lru':
                    del entries[key]
            elif len(entries)==ways:
                del entries[next(iter(entries))]
            entries[key] = actual
        yield choice


def configs():
    for layout in (((2,256),),((2,128),(1,128)),((3,128),(2,128)),
                   ((3,64),(2,128),(1,64)),((3,128),(2,64),(1,64))):
        for ways in (1,2,4):
            for policy in (['fifo'] if ways==1 else ['fifo','lru']):
                yield layout,ways,policy


def main():
    _,y,test = features()
    _,mask = targets(y)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('dataset seed layout ways policy tokens baseline matches taken hits lost correct bank_hits'.split())
        for dataset,x,t in datasets(test):
            preds = {seed:T.cat(list(predict(x,seed))) for seed in (116,117,118)}
            windows = t.view(-1,95).tolist()
            for layout,ways,policy in configs():
                key = '-'.join(f'{k}x{n}' for k,n in layout)
                alt = T.tensor([v for window in windows for v in replay(window,layout,ways,policy)])
                for seed,pred in preds.items():
                    take = (alt>=0)&(pred!=alt)
                    hits = take&(alt==t)
                    out.writerow([dataset,seed,key,ways,policy,len(t),int((pred==t).sum()),
                                  int((alt>=0).sum()),int(take.sum()),int(hits.sum()),
                                  int((take&(pred==t)).sum()),int((T.where(take,alt,pred)==t).sum()),
                                  int((hits&mask[t]).sum())])
                f.flush()


if __name__=='__main__':
    main()
