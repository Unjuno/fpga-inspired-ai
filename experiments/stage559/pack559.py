"""Compare soft training followed by thresholding to hard training and exact table lookup."""
from pathlib import Path
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage556'))
from lut556 import T, W, V, F, Net, data, train


@T.no_grad()
def check(net,rows):
    # Four selector bits per channel stored in a nibble. Sign embedding
    # and nibble containers here are widened for PyTorch indexing.
    weights = 1 << T.arange(4)
    selectors = ((net.inner>=0).long()*weights).sum(1)
    bits = (net.embed.weight>=0).long()
    lane = T.arange(W)
    for i in range(4):
        assert T.equal(net.tables()[:,i],net.outer[lane,(selectors>>i)&1])
    total = hits = changed = 0
    net.mode = 'hard'
    for b in rows.split(512):
        x,y = b[:,:4],b[:,4]
        a,c,d,e = bits[x].unbind(1)
        branch = (selectors>>(2*a+c))&1
        packed = net.outer[lane,branch,2*d+e]
        assert T.equal(packed,net.features(x))
        logits = net.out(packed)
        total += F.cross_entropy(logits,y,reduction='sum').item()
        ids = logits.argmax(1)
        hits += (ids==y).sum().item()
        net.mode = 'soft'
        changed += (net(x).argmax(1)!=ids).sum().item()
        net.mode = 'hard'
    return total/len(rows),hits/len(rows),changed


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed mode domain n hard_nll hard_acc soft_hard_flips constants'.split())
        for seed in range(201,207):
            for mode in ('hard','soft'):
                for kind in ('flat','bound','frozen'):
                    T.manual_seed(seed)
                    init = Net('0123',kind,mode)
                    with T.no_grad():
                        logits = init(data(352)[:128,:4])
                        if kind=='flat':
                            ref = logits
                        else:
                            assert T.equal(logits,ref)
                net = train((seed,'0123','bound',mode))
                net.mode = 'hard'
                bits = net.inner>=0
                constants = int((bits.all(1)|~bits.any(1)).sum())
                for domain in (329,364):
                    rows = data(domain)
                    out.writerow([seed,mode,domain,len(rows),*check(net,rows),constants])
                    f.flush()
