"""Separate ranking loss due to limited bank depth and low precision."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage116'))
from readout import T,setup,coarse,errors


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input bits depth tokens conflicts missing errors'.split())
        for seed,w,layouts,test in setup():
            if not seed:
                continue
            p = layouts['refit']
            bank = p.argsort()%16
            for key,h,_ in test:
                dense = h@w.T
                ref = dense.topk(5).indices.sort().values
                banks = bank[ref]
                peak = (banks[:,:,None]==banks[:,None,:]).sum(-1).amax(-1)
                for bits in (6,8,32):
                    scores = dense if bits==32 else coarse(h,w,bits)
                    v,j = scores[:,p].reshape(len(h),128,16).topk(3,dim=1)
                    j = p[j*16+T.arange(16)]
                    for d in (0,1,2,3):
                        ids = (j[:,:d].flatten(1).gather(1,v[:,:d].flatten(1).topk(8).indices)
                               if d else scores.topk(8).indices)
                        miss,err = errors(h,w,ref,ids)
                        conflict = int((peak>d).sum()) if d else 0
                        assert conflict<=miss<=err
                        out.writerow([seed,key,bits,d,len(h),conflict,miss,err])
            f.flush()


if __name__=='__main__':
    main()
