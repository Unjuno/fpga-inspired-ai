"""Requantize 24 tables into a common integer scale before summation."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage161'))
from integer import T,features,fit,read_head,products


def align(table,scale,bits):
    # Static per-group center scale ratio. Activation scale is common to all groups.
    limit = (1<<bits)-1
    ratio = scale/scale.amax(0,keepdim=True)
    mult = (ratio*limit).round().int()
    return table*mult,scale.amax(0)/limit


def main():
    h,y,test = features()
    teacher = fit(h,y,116)
    q,s,ids = read_head()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits input tokens correct flips nll kl changed max_sum peak_error'.split())
        for key,x,target in test:
            ref = (x@teacher.T).log_softmax(1)
            for bits in (3,4,6,8,10,12):
                peak = error = changed = 0
                outputs = []
                for a in x.split(128):
                    table,scale,_ = products(a,q,s,'token')
                    idx = ids[:,None,:].expand(-1,len(a),-1)
                    control = (table*scale).gather(2,idx).sum(0)
                    # Cancel the token activation scale before computing fixed ratios.
                    values,base = align(table,s,bits)
                    total = values.gather(2,idx).sum(0,dtype=T.int32)
                    peak = max(peak,int(total.abs().max()))
                    z = total*(base*(a.abs().amax(1,keepdim=True).clamp_min(1e-12)/127))
                    error = max(error,float((z-control).abs().max()))
                    changed += int((z.argmax(1)!=control.argmax(1)).sum())
                    outputs.append(z)
                assert peak<=24*15748*((1<<bits)-1)<2**31
                est = T.cat(outputs).log_softmax(1)
                choice = est.argmax(1)
                out.writerow([bits,key,len(x),int((choice==target).sum()),int((choice!=ref.argmax(1)).sum()),
                              float(-est.gather(1,target[:,None]).double().sum()),
                              float((ref.exp()*(ref-est)).double().sum()),changed,peak,error])
            f.flush()


if __name__=='__main__':
    main()
