"""Apply the 10-bit alignment and 16-bit RAM path to directly learned heads."""
import csv
import sys
import struct
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage173'))
from generalize import T,load,features,restore,decode
from pack import pack,unpack


def packed(c,ids):
    buf = pack(c,ids,6,True)
    q = decode(buf[96:1248],6).view(24,16,4).int()-31
    s = T.tensor(struct.unpack('<24f',buf[:96])).view(24,1,1)
    w,index = unpack(buf,16,6,True)
    assert T.equal(q*s,w) and T.equal(ids,index)
    return buf,q,s


def inputs(x,q,s):
    scale = x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127
    a = (x/scale).round().int().view(-1,24,4).transpose(0,1)
    products = (a.unsqueeze(2)*q[:,None,:,:]).sum(3,dtype=T.int32)
    m = (1023*s/s.max()).round().int()
    rounded = (products*m+256)>>9
    assert products.abs().max()<=15748 and rounded.abs().max()<=32767
    return products,m,rounded,scale*(s.max()*512/1023)


def main():
    _,_,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed warm input tokens correct flips nll kl peak'.split())
        for seed in (116,117,118):
            for warm in (0,4):
                c,ids = load(seed,warm)
                buf,q,s = packed(c,ids)
                if warm==4:
                    (ROOT/f'head_{seed}.bin').write_bytes(buf)
                dense = restore(c,ids)
                for key,h,y in test:
                    ref = (h@dense.T).log_softmax(1)
                    scores = []
                    peak = 0
                    for x in h.split(128):
                        _,_,values,factor = inputs(x,q,s)
                        total = values.gather(2,ids[:,None,:].expand(-1,len(x),-1)).sum(0,dtype=T.int32)
                        peak = max(peak,int(total.abs().max()))
                        scores.append(total*factor)
                    est = T.cat(scores).log_softmax(1)
                    choice = est.argmax(1)
                    out.writerow([seed,warm,key,len(y),int((choice==y).sum()),int((choice!=ref.argmax(1)).sum()),
                                  float(-est.gather(1,y[:,None]).double().sum()),
                                  float((ref.exp()*(ref-est)).double().sum()),peak])
                f.flush()


if __name__=='__main__':
    main()
