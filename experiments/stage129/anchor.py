"""Translation-invariant bank screening from the first cycle of scores."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage128'))
from offsets import T,batches,evaluate


def center(x,mode,bits):
    prefix = x[:,:16]
    if mode=='first':
        anchor = prefix[:,:1]
    elif mode=='maximum':
        anchor = prefix.amax(1,keepdim=True)
    elif mode=='mean':
        anchor = prefix.sum(1,keepdim=True,dtype=T.int32)>>4
    else:
        raise ValueError(mode)
    return x-anchor+(1<<(bits-1))


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input mode bits tokens floor ceiling missing errors'.split())
        for seed,key,h,w,ref,p,score in batches():
            delta = (T.arange(len(h),dtype=T.int32)[:,None]*997)%8193-4096
            for mode in ('first','maximum','mean'):
                shifted = center(score+delta,mode,11)
                assert T.equal(shifted,center(score,mode,11))
                for bits in (8,9,10,11):
                    adjusted = shifted-1024+(1<<(bits-1))
                    out.writerow([seed,key,mode,bits,*evaluate(h,w,ref,p,adjusted,(1<<bits)-1)])
            f.flush()


if __name__=='__main__':
    main()
