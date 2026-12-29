"""Threshold feedback from first-round bank winners."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage112'))
from bank_transfer import T,inputs,errors


@T.no_grad()
def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('input layout rank tokens retries extra peak missing errors'.split())
        for key,name,h,w,ref,v,j,_ in inputs():
            winners = v[:,0].topk(8).values
            for rank in (5,6,7,8):
                send = v[:,1:]>=winners[:,rank-1,None,None]
                count = send.sum((1,2))
                allowed = v.clone()
                allowed[:,1:].masked_fill_(~send,-T.inf)
                ids = j.flatten(1).gather(1,allowed.flatten(1).topk(8).indices)
                out.writerow([key,name,rank,len(h),int((count>0).sum()),int(count.sum()),
                              int(count.max()),*errors(h,w,ref,ids)])


if __name__=='__main__':
    main()
