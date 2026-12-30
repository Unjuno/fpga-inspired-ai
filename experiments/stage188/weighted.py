"""Test whether a rare-target loss weight recovers recall under fixed capacity."""
import sys
from pathlib import Path
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage185'))
from budget import T,features,examples,train,mapping,encode
from direct import restore


def main(seed):
    h,y,test = features()
    transfer = list(examples())
    rare = mapping(y,65,'hot')==64
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for budget in (64,128):
            index = mapping(y,budget,'hot')
            for factor in (1,4,16):
                weight = 1.+(factor-1)*rare.float()
                c,ids = train(h,y,seed,index,budget,weight)
                n = len(ids[:21].T.unique(dim=0))
                w = restore(c,ids)
                buf = c.numpy().astype('<f4').tobytes()+encode(ids[:21],4)
                (ROOT/f'{seed}_{budget}_{factor}.bin').write_bytes(buf)
                for dataset,rows in [('stage124',test),('stage112',transfer)]:
                    for key,a,t in rows:
                        z = a@w.T
                        pred = z.argmax(1)
                        hit = pred==t
                        out.writerow([seed,budget,factor,n,dataset,key,len(t),int(hit.sum()),
                                      int(rare[t].sum()),int(rare[pred].sum()),int((hit & rare[t]).sum()),
                                      float(T.nn.functional.cross_entropy(z,t,reduction='sum'))])
                f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
