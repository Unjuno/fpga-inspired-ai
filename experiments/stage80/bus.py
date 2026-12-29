"""Transition counts on quantized KV writes with independently inverted lanes."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage61'))
from block import T,trial,domains


@T.no_grad()
def capture(model,batches):
    result = {}
    for x,_ in batches:
        caches = []
        for block in model.blocks:
            k,v = [T.empty(len(x),2,x.shape[1],d) for d in (24,block.att.r)]
            caches.append((k,v))
        model(x,caches=caches)
        for i,pair in enumerate(caches):
            for kind,z in zip('KV',pair):
                a = z.transpose(1,2).flatten(2).numpy()
                result.setdefault((i,kind),[]).append(a)
    return {key:np.concatenate(values) for key,values in result.items()}


def traces():
    m = trial.make('A',34101,'eager').eval()
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    scales = {}
    for domain,bs in {'cal':cal,**domains()}.items():
        for key,z in capture(m,bs).items():
            if domain=='cal':
                scales[key] = np.maximum(np.abs(z).max((0,1)),1e-12)/127
            codes = np.rint(z/scales[key])
            yield domain,*key,codes.clip(-127,127).astype('i1'),int((abs(codes)>127).sum())


def encode(q,mode):
    x = q.view('u1')
    if mode=='twos':
        return x
    if mode=='gray':
        return x^(x>>1)
    if mode=='sign':
        return abs(q).astype('u1')|(x&128)
    raise ValueError(mode)


def decode(x,mode):
    if mode=='gray':
        for shift in (1,2,4):
            x = x^(x>>shift)
    if mode=='sign':
        return np.where(x&128,-(x&127).astype('i2'),x&127).astype('i1')
    return x.view('i1')


def cost(words):
    # Shape: independent sequences, time, parallel groups, bytes/group.
    width = words.shape[-1]*8
    d = np.bitwise_count(words[:,1:]^words[:,:-1]).sum(-1,dtype=np.int32)
    flip = 2*d>width+1
    return int(d.sum()),int(np.minimum(d,width+1-d).sum()),int(flip.sum()),d.size


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain layer kind mode width values clips comparisons plain inverted flags'.split())
        for domain,layer,kind,q,clips in traces():
            for mode in ('twos','gray','sign'):
                x = encode(q,mode)
                np.testing.assert_array_equal(decode(x,mode),q)
                for n in (1,2,4,8):
                    words = x.reshape(*q.shape[:2],-1,n)
                    plain,inv,flags,count = cost(words)
                    out.writerow([domain,layer,kind,mode,n*8,q.size,clips,count,plain,inv,flags])
            f.flush()


if __name__=='__main__':
    main()
