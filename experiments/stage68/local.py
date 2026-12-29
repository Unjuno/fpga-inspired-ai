"""Measure alignment residuals on identical inputs to each layer."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
for stage in (67,61):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from align import T,trial,Down,align
from block import domains


def residuals(z,linear,group):
    down = Down(linear,group,0,'wide')
    a = z.numpy().reshape(-1,192//group,group)
    scale = abs(a).max(2,keepdims=True)/31
    e = np.ceil(np.log2(np.where(scale==0,1.,scale))).astype(np.int32)
    q = np.rint(np.ldexp(a,-e)).clip(-31,31).astype(np.int32)
    w = down.q.reshape(96,-1,group).transpose(1,2,0)
    partial = (q.transpose(1,0,2)@w).transpose(1,0,2)
    ref = np.ldexp(partial.astype(float),e).sum(1)
    norm = np.sqrt(np.mean(ref**2))
    for guard in (0,2,4,8):
        for mode in ('floor','zero','even'):
            result = align(partial,e,guard,mode)
            err = result.astype(float)-ref
            yield [guard,mode,norm,np.mean(err),np.sqrt(np.mean(err**2)),
                   np.max(abs(err)),np.mean(err==0)]


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    layers = [b.ff.down for b in dense.blocks]
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain layer group guard mode ref_rms bias rmse peak exact'.split())
        for domain,bs in domains().items():
            samples = {p:[] for p in layers}
            def hook(p,args):
                samples[p].append(args[0].flatten(0,1))
            handles = [p.register_forward_pre_hook(hook) for p in layers]
            for x,_ in bs:
                dense(x)
            for h in handles:
                h.remove()
            for i,p in enumerate(layers):
                z = T.cat(samples[p])
                for g in (8,16,32,64):
                    for row in residuals(z,p,g):
                        out.writerow([domain,i,g,*row])
                f.flush()


if __name__=='__main__':
    main()
