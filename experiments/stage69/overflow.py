"""Narrow the final integer sum with saturation or modular wrap."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage67'))
from align import T,trial,Down,shift
from block import domains


def sums(z,layer):
    a = z.numpy().reshape(-1,12,16)
    scale = np.abs(a).max(axis=2,keepdims=True)/31
    e = np.ceil(np.log2(np.where(scale==0,1.,scale))).astype(np.int32)
    q = np.rint(np.ldexp(a,-e)).clip(-31,31).astype(np.int32)
    weights = Down(layer,16,0,'wide').q
    w = weights.reshape(96,12,16).transpose(1,2,0)
    partial = (q.transpose(1,0,2)@w).transpose(1,0,2)
    top = e.max(1,keepdims=True)
    value = shift(partial,top-e,'even').sum(axis=1,dtype=np.int32)
    bound = 31*np.abs(weights).sum(1)
    assert (np.abs(value)<=bound).all()
    return value,top[:,0],int(bound.max()).bit_length()+1


def narrow(x,bits,mode):
    sign = 1<<(bits-1)
    if mode=='sat':
        return x.clip(-sign,sign-1)
    if mode=='wrap':
        return (x+sign)%(2*sign)-sign
    raise ValueError(mode)


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    layers = [b.ff.down for b in dense.blocks]
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('domain layer safe_bits bits mode values overflow rel_rmse peak'.split())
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
                v,e,safe = sums(T.cat(samples[p]),p)
                ref = np.ldexp(v.astype(float),e)
                rms = np.sqrt(np.mean(ref**2))
                for bits in range(12,21):
                    for mode in ('sat','wrap'):
                        y = narrow(v,bits,mode)
                        err = np.ldexp((y-v).astype(float),e)
                        writer.writerow([domain,i,safe,bits,mode,v.size,np.count_nonzero(y!=v),
                                         np.sqrt(np.mean(err**2))/rms,abs(err).max()])
                f.flush()


if __name__=='__main__':
    main()
