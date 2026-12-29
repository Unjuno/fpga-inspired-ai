"""Use training overflow masks to assign output lanes to replay groups."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage72'))
from replay import traces,detect


def assign(flags,width,policy):
    n = flags.shape[1]
    if policy=='native':
        return np.arange(n)
    if policy.startswith('random'):
        return np.random.default_rng(int(policy[-1])).permutation(n)
    freq = flags.sum(0)
    if policy=='frequency':
        return np.argsort(-freq,kind='stable')
    assert policy=='overlap'
    left = set(range(n))
    order = []
    # Start each tile with the busiest lane. Add the most covered events.
    overlap = flags.astype(np.int32).T.copy()
    while left:
        covered = np.zeros(len(flags),dtype=bool)
        for k in range(width):
            scores = overlap@covered.astype(np.int32) if k else freq
            best = max(left,key=lambda i:(scores[i],freq[i],-i))
            covered |= flags[:,best]
            order.append(best)
            left.remove(best)
    return np.array(order)


def main():
    plans = {}
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('domain layer bits width policy tiles retries replayed'.split())
        for domain,i,t in traces():
            for bits in (14,15,16):
                _,flags = detect(t,bits)
                for width in (4,8,16,32):
                    for policy in ('native','frequency','overlap','random0','random1','random2'):
                        key = i,bits,width,policy
                        if domain=='cal':
                            plans[key] = assign(flags,width,policy)
                        perm = plans[key]
                        np.testing.assert_array_equal(np.sort(perm),np.arange(96))
                        masks = flags[:,perm].reshape(-1,width).any(1)
                        replay = np.repeat(masks,width).reshape(-1,96)[:,np.argsort(perm)]
                        assert np.all(replay|~flags)
                        writer.writerow([domain,*key,masks.size,masks.sum(),replay.sum()])
            f.flush()


if __name__=='__main__':
    main()
