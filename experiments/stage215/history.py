"""Direct-mapped tagged successor cache with write after prediction."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage210'))
from codes import T,features,targets,read,inputs,packed,unique,score,datasets


def lookup(tokens,k,size):
    # At step i the only available targets are tokens[:i].
    for i in range(len(tokens)):
        if i==0:
            table = {}
        key = tuple(tokens[i-k:i]) if i>=k else ()
        addr = sum(v<<(3*j) for j,v in enumerate(key))%size if key else 0
        tag,alt,confident = table.get(addr,(None,-1,False))
        hit = bool(key) and tag==key
        yield (alt if hit else -1),hit and confident
        if key:
            table[addr] = key,tokens[i],hit and alt==tokens[i]


def trace(t,k,size):
    windows = t.view(-1,95).tolist()
    pairs = [p for window in windows for p in lookup(window,k,size)]
    alt,conf = zip(*pairs)
    return T.tensor(alt),T.tensor(conf)


def predict(x,seed):
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    for batch in x.split(512):
        _,_,v,_ = inputs(batch,q,s)
        yield (score(v[:21],codes)[:,inv]+score(v[21:],index[21:])).argmax(1)


def main():
    _,y,test = features()
    _,mask = targets(y)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('dataset seed context entries confirm tokens baseline matches taken hits lost correct bank_hits'.split())
        for dataset,x,t in datasets(test):
            preds = {seed:T.cat(list(predict(x,seed))) for seed in (116,117,118)}
            for k in (1,2,3):
                for size in (16,64,256,2048):
                    alt,sure = trace(t,k,size)
                    for confirm in (0,1):
                        match = sure if confirm else alt>=0
                        for seed,pred in preds.items():
                            take = match & (pred!=alt)
                            hits = take & (alt==t)
                            out.writerow([dataset,seed,k,size,confirm,len(t),int((pred==t).sum()),
                                          int(match.sum()),int(take.sum()),int(hits.sum()),
                                          int((take&(pred==t)).sum()),int((T.where(match,alt,pred)==t).sum()),
                                          int((hits&mask[t]).sum())])
                    f.flush()


if __name__=='__main__':
    main()
