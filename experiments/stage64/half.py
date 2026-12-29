"""FP16 scale control and packed payload roundtrip."""
import sys
from pathlib import Path
import copy
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage61'))
from block import T, trial, evaluate


def codes(x,bits,group,mode):
    a = x.reshape(-1,group)
    limit = 2**(bits-1)-1
    s = a.abs().amax(1,keepdim=True)/limit
    s = T.where(s==0,1.,s)
    if mode=='half':
        meta = s.half()
        s = meta.float()
    else:
        e = s.log2().ceil()
        assert (e>=-128).all() and (e<=127).all()
        meta = e.to(T.int8)
        s = meta.float().exp2()
    assert T.isfinite(s).all() and (s>0).all()
    q = (a/s).round().clamp(-limit,limit)
    return q,meta,s


def pack_test(x,bits,group,mode):
    q,meta,s = codes(x,bits,group,mode)
    raw = ((q.numpy().astype(np.int16)[...,None] >> np.arange(bits))&1).astype('u1')
    body = np.packbits(raw.reshape(len(q),-1),axis=1,bitorder='little')
    buf = np.concatenate([meta.numpy().view('u1'),body],axis=1).tobytes()
    n = 1 if mode=='pow2' else 2
    assert len(buf)*8==x.numel()*bits+len(q)*8*n
    rows = np.frombuffer(buf,dtype='u1').reshape(len(q),-1)
    hdr = rows[:,:n].copy()
    scale = np.exp2(hdr.view('i1').astype('f')) if n==1 else hdr.view('<f2').astype('f')
    digits = np.unpackbits(rows[:,n:],axis=1,bitorder='little').reshape(len(q),group,bits)
    coeff = 1<<np.arange(bits)
    coeff[-1] *= -1
    decoded = (digits@coeff).astype('f')*scale
    np.testing.assert_array_equal(decoded,(q*s).numpy())


def variant(dense,bits,group,mode):
    m = copy.deepcopy(dense)
    def hook(p,args):
        q,_,s = codes(args[0],bits,group,mode)
        return ((q*s).reshape_as(args[0]),)
    for b in m.blocks:
        b.ff.down.register_forward_pre_hook(hook)
    return m


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    sample = T.randn(128,192,generator=T.Generator().manual_seed(64))
    sample[0].zero_()
    for bits in (4,6,8):
        for group in (4,8,16,32):
            for mode in ('pow2','half'):
                g = group if mode=='pow2' else 2*group
                pack_test(sample,bits,g,mode)
                variants[bits,g,mode,bits+8/group] = variant(dense,bits,g,mode)
    evaluate(dense,variants,ROOT/'raw.csv','bits group mode bits_per_value')


if __name__=='__main__':
    main()
