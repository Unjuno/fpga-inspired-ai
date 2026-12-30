"""Balance frequency load across the remaining 63 prefix slots."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage185'))
from budget import T,features,examples,train,encode
from direct import restore


def buckets(y,policy):
    count = y.bincount(minlength=2048)
    order = count.argsort(descending=True,stable=True)
    rank = order.argsort()
    index = rank.clamp_max(127)
    if policy=='private':
        return index
    load = [0]*63
    for i,token in enumerate(order[64:].tolist()):
        if not count[token]:
            break
        j = i%63 if policy=='stripe' else load.index(min(load))
        index[token] = 64+j
        load[j] += int(count[token])
    assert len(index.unique())==128
    return index


def main(seed):
    h,y,test = features()
    transfer = list(examples())
    count = y.bincount(minlength=2048)
    rank = count.argsort(descending=True,stable=True).argsort()
    band = (rank>=64).long()+(rank>=127).long()+(count==0).long()
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for policy in ('private','stripe','greedy'):
            index = buckets(y,policy)
            load = T.bincount(index[y],minlength=128)[64:127]
            weight = 1.+3*(rank>=64).float()
            c,ids = train(h,y,seed,index,128,weight)
            buf = c.numpy().astype('<f4').tobytes()+encode(ids[:21],4)
            if policy=='private':
                assert buf==(ROOT.parent/f'stage188/{seed}_128_4.bin').read_bytes()
            else:
                (ROOT/f'{seed}_128_{policy}.bin').write_bytes(buf)
            w = restore(c,ids)
            for dataset,rows in [('stage124',test),('stage112',transfer)]:
                for key,a,t in rows:
                    z = a@w.T
                    pred = z.argmax(1)
                    hit = pred==t
                    stats = [int((hit & (band[t]==j)).sum()) for j in range(4)]
                    out.writerow([seed,policy,len(ids[:21].T.unique(dim=0)),int(load.min()),int(load.max()),
                                  dataset,key,len(t),int(hit.sum()),*stats,
                                  float(T.nn.functional.cross_entropy(z,t,reduction='sum'))])
                f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
