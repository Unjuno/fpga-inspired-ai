"""Detect narrow prefix overflow and replay affected output tiles."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage71'))
from prefix import T, trial, domains, terms


def detect(t,bits):
    limit = 1<<(bits-1)
    acc = np.zeros_like(t[:,0])
    flagged = np.zeros_like(acc,dtype=bool)
    for i in range(t.shape[1]):
        raw = acc+t[:,i]
        flagged |= (raw < -limit)|(raw >= limit)
        acc = ((raw+limit)&(2*limit-1))-limit
    return acc,flagged


@T.no_grad()
def traces():
    dense = trial.make('A',34101,'eager').eval()
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    layers = [b.ff.down for b in dense.blocks]
    for domain,bs in {'cal':cal,**domains()}.items():
        samples = {p:[] for p in layers}
        def hook(p,args):
            samples[p].append(args[0].flatten(0,1))
        handles = [p.register_forward_pre_hook(hook) for p in layers]
        for x,_ in bs:
            dense(x)
        for h in handles:
            h.remove()
        for i,p in enumerate(layers):
            yield domain,i,terms(T.cat(samples[p]),p)


def main():
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('domain layer bits width outputs flags tiles retries replayed changed'.split())
        for domain,i,t in traces():
            ref = t.sum(1,dtype=np.int32)
            for bits in (14,15,16,17):
                acc,flags = detect(t,bits)
                changed = np.count_nonzero(acc!=ref)
                for width in (1,4,8,16,32,96):
                    retry = flags.reshape(-1,width).any(1)
                    mask = np.repeat(retry,width).reshape(ref.shape)
                    fixed = acc.copy()
                    if mask.any():
                        fixed[mask] = t.transpose(0,2,1)[mask].sum(1,dtype=np.int32)
                    np.testing.assert_array_equal(fixed,ref)
                    writer.writerow([domain,i,bits,width,ref.size,flags.sum(),retry.size,
                                     retry.sum(),mask.sum(),changed])
            f.flush()


if __name__=='__main__':
    main()
