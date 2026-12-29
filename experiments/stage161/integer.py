"""Use packed shared weights and integer product tables on the held-out text."""
import struct
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage159'))
from pack import T,features,fit,unpack,decode


def read_head():
    buf = (ROOT.parent/'stage159/head116.bin').read_bytes()
    c,ids = unpack(buf,16,6,True)
    q = decode(buf[96:1248],6).view(24,16,4)-31
    scale = T.tensor(struct.unpack('<24f',buf[:96])).view(24,1,1)
    assert T.equal(q*scale,c) and q.abs().max()<=31
    return q.int(),scale,ids


def products(x,q,s,mode):
    a = x.view(-1,24,4).transpose(0,1)
    dims = {'token':(0,2),'block':(2,)}[mode]
    scale = a.abs().amax(dims,keepdim=True).clamp_min(1e-12)/127
    code = (a/scale).round().int()
    table = (code.unsqueeze(2)*q[:,None,:,:]).sum(3,dtype=T.int32)
    assert code.abs().max()<=127 and table.abs().max()<=15748
    return table,scale*s,(code*scale).transpose(0,1).reshape(-1,96)


def main():
    h,y,test = features()
    w = fit(h,y,116)
    q,s,ids = read_head()
    dense = (q*s).gather(1,ids[:,:,None].expand(-1,-1,4)).transpose(0,1).reshape(-1,96)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode input tokens correct flips nll kl peak error'.split())
        for key,x,target in test:
            ref = (x@w.T).log_softmax(1)
            for mode in ('fp32','token','block'):
                logits = []
                peak = 0
                error = 0.
                for a in x.split(128):
                    if mode=='fp32':
                        z = a@dense.T
                    else:
                        table,scale,recon = products(a,q,s,mode)
                        z = (table*scale).gather(2,ids[:,None,:].expand(-1,len(a),-1)).sum(0)
                        control = recon@dense.T
                        T.testing.assert_close(z,control,rtol=1e-5,atol=2e-5)
                        peak = max(peak,int(table.abs().max()))
                        error = max(error,float((z-control).abs().max()))
                    logits.append(z)
                est = T.cat(logits).log_softmax(1)
                choice = est.argmax(1)
                out.writerow([mode,key,len(x),int((choice==target).sum()),int((choice!=ref.argmax(1)).sum()),
                              float(-est.gather(1,target[:,None]).double().sum()),
                              float((ref.exp()*(ref-est)).double().sum()),peak,error])


if __name__=='__main__':
    main()
