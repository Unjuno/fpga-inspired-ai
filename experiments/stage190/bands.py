"""Separate rare hits by dictionary allocation and training coverage."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage189'))
from budget_integer import T,features,examples,read,restore,inputs,packed,unique,score


def main():
    _,y,test = features()
    transfer = list(examples())
    count = y.bincount(minlength=2048)
    rank = count.argsort(descending=True,stable=True).argsort()
    band = (rank>=64).long()+(rank>=127).long()+(count==0).long()
    assert int((count>0).sum())>=127
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed factor dataset precision band ids tokens predictions hits'.split())
        for seed in (116,117,118):
            for factor in (1,4,16):
                c,ids = read(seed,128,factor,188)
                w = restore(c,ids)
                _,q,s = packed(c,ids)
                codes,index,*_ = unique(ids[:21])
                for dataset,rows in [('stage124',test),('stage112',transfer)]:
                    target = T.cat([t for _,_,t in rows])
                    predictions = {'fp32':[],'int':[]}
                    for _,a,_ in rows:
                        for x in a.split(256):
                            predictions['fp32'].append((x@w.T).argmax(1))
                            _,_,v,_ = inputs(x,q,s)
                            z = score(v[:21],codes)[:,index]+score(v[21:],ids[21:])
                            predictions['int'].append(z.argmax(1))
                    for precision,chunks in predictions.items():
                        pred = T.cat(chunks)
                        for j,label in enumerate(['top64','private','shared_seen','unseen']):
                            mask = band[target]==j
                            out.writerow([seed,factor,dataset,precision,label,int((band==j).sum()),
                                          int(mask.sum()),int((band[pred]==j).sum()),int(((pred==target)&mask).sum())])
                    f.flush()


if __name__=='__main__':
    main()
