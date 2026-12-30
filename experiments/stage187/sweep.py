"""Probe the small-budget limit and measure how often the rare tail wins."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage185'))
from budget import train,mapping,T,features,examples
from direct import restore


def main(seed):
    h,y,test = features()
    transfer = list(examples())
    rare = mapping(y,65,'hot')==64
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for budget in (1,8,32,64):
            for policy in (['hot'] if budget==1 else ['hot','split']):
                index = mapping(y,budget,policy)
                c,ids = train(h,y,seed,index,budget)
                n = len(ids[:21].T.unique(dim=0))
                w = restore(c,ids)
                for dataset,rows in [('stage124',test),('stage112',transfer)]:
                    for key,a,t in rows:
                        z = a@w.T
                        pred = z.argmax(1)
                        hit = pred==t
                        out.writerow([seed,budget,policy,n,dataset,key,len(t),int(hit.sum()),
                                      int(rare[t].sum()),int(rare[pred].sum()),int((hit & rare[t]).sum()),
                                      float(T.nn.functional.cross_entropy(z,t,reduction='sum'))])
                f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
