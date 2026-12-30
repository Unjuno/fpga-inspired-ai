"""Construct two-token votes to challenge arithmetic reassociation at ties."""
from pathlib import Path
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage579'))
from chain579 import Chain, ROM, V, split, fit


def main():
    base,_ = split()
    counts = fit(base)
    model,ref = Chain(counts),ROM(counts)
    ids = np.array([model.index[k] for k in ref.index],dtype=np.int64)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('weight delta n ties exact scaled fused replay'.split())
        for a in (4,8):
            for delta in (0,-1e-14,1e-14):
                flips = np.zeros(4,dtype=int)
                ties = 0
                for start in range(0,len(ids),256):
                    rows = ids[start:start+256]
                    idx = np.arange(len(rows))
                    p = ref.probs[start:start+256].copy()
                    first = p.argmax(1)
                    p[idx,first] = -1
                    second = p.argmax(1)
                    p[idx,first] = model.top[rows]
                    ratio = (model.top[rows]-model.second[rows])*a/(16-a)
                    q = np.zeros((len(rows),V))
                    q[idx,second] = (1+ratio)/2+delta
                    q[idx,first] = 1-q[idx,second]
                    assert q.min()>=0 and q.max()<=1
                    score = p*a+q*(16-a)
                    want = score.argmax(1)
                    ties += int((score[idx,first]==score[idx,second]).sum())
                    for mode in range(4):
                        model.mode = mode
                        got = model.reduce(rows,np.full_like(rows,a),q)
                        flips[mode] += int((got!=want).sum())
                out.writerow([a,delta,len(ids),ties,*flips])
                f.flush()


if __name__=='__main__':
    main()
