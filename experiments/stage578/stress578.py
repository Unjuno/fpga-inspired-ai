"""Challenge the top-one guard with a unit vote for the nearest rival."""
from pathlib import Path
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage576'))
from win576 import Winner, ROM, split, fit, V


def main():
    base,_ = split()
    counts = fit(base)
    model,ref = Winner(counts),ROM(counts)
    assert ref.index==model.index
    ids = np.arange(len(counts),dtype=np.int64)
    # The most adversarial vote for preserving a winner is a point mass at
    # the highest-scoring nonwinner, selecting the lowest index on a tie.
    second = np.empty_like(ids)
    for group in np.array_split(ids,128):
        p = ref.probs[group]
        p[np.arange(len(group)),model.winner[group]] = -1
        second[group] = p.argmax(1)
    assert np.array_equal(ref.probs[ids,second],model.second)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('weight n certified failures defeated ties sampled errors'.split())
        for a in range(17):
            w = np.full_like(ids,a)
            guarded = model.decide(ids,w)
            top = model.top*a
            rival = model.second*a+(16-a)
            lost = (rival>top)|((rival==top)&(second<model.winner))
            failures = int((lost&guarded).sum())
            sample = np.unique(np.r_[ids[::32],ids[rival==top][:128]])
            q = np.zeros((len(sample),V))
            q[np.arange(len(sample)),second[sample]] = 1
            want = (ref.probs[sample]*a+q*(16-a)).argmax(1)
            got = model.reduce(sample,w[sample],q)
            errors = int((want!=got).sum())
            out.writerow([a,len(ids),guarded.sum(),failures,lost.sum(),
                          (rival==top).sum(),len(sample),errors])
            assert failures==0 and errors==0


if __name__=='__main__':
    main()
