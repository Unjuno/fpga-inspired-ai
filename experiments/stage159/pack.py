"""Round-trip packed product codebooks before evaluating next-token predictions."""
from pathlib import Path
import csv
import numpy as np
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage154'))
from tune import T,features,fit,cluster,restore,report,tune


def encode(values,bits):
    v = values.numpy().astype(np.int32).reshape(-1)
    assert v.min()>=0 and v.max()<(1<<bits)
    return np.packbits((v[:,None]>>np.arange(bits))&1,bitorder='little').tobytes()


def decode(buf,bits):
    a = np.unpackbits(np.frombuffer(buf,dtype=np.uint8),bitorder='little')
    return T.from_numpy(a.reshape(-1,bits)@(1<<np.arange(bits)))


def pack(c,ids,bits,block):
    limit = (1<<(bits-1))-1
    scale = c.abs().amax((1,2) if block else (0,1,2),keepdim=True).clamp_min(1e-12)/limit
    q = (c/scale).round().long()+limit
    return (scale.numpy().astype('<f4').tobytes()+encode(q,bits)+
            encode(ids,c.shape[1].bit_length()-1))


def unpack(buf,k,bits,block):
    n = 96 if block else 4
    end = n+12*k*bits
    ib = k.bit_length()-1
    assert len(buf)==end+6144*ib
    scale = T.from_numpy(np.frombuffer(buf[:n],dtype='<f4').copy()).view(-1,1,1)
    q = decode(buf[n:end],bits).view(24,k,4)-((1<<(bits-1))-1)
    return q*scale,decode(buf[end:],ib).view(24,2048)


def trained(h,w,k):
    c,ids = cluster(h,w,k,'activation')
    for epoch,values in tune(h,w,c,ids,return_centers=True):
        if epoch==4:
            return values,ids


def main():
    h,y,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k format input tokens correct flips nll kl'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            for k in (16,64,256):
                c,ids = trained(h,w,k)
                report(out,seed,k,'fp32',test,w,restore(c,ids))
                for bits in (4,6,8):
                    for block,name in ((False,'global'),(True,'block')):
                        buf = pack(c,ids,bits,block)
                        values,index = unpack(buf,k,bits,block)
                        assert T.equal(ids,index)
                        if seed==116 and k==16 and block and bits==6:
                            (ROOT/'head116.bin').write_bytes(buf)
                        report(out,seed,k,name+str(bits),test,w,restore(values,index))
                        f.flush()


if __name__=='__main__':
    main()
