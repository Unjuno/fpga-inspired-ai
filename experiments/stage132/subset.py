"""Subsample the prefix before computing a shared mean."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage128'))
from offsets import T,batches,evaluate


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed input count stride bits tokens floor ceiling missing errors'.split())
        for seed,key,h,w,ref,p,score in batches():
            for count in (2,4,8,16):
                for stride in sorted({1,16//count}):
                    anchor = score[:,:stride*count:stride].sum(1,keepdim=True,dtype=T.int32)//count
                    for bits in (9,10):
                        adjusted = score-anchor+(1<<(bits-1))
                        out.writerow([seed,key,count,stride,bits,*evaluate(h,w,ref,p,adjusted,(1<<bits)-1)])
            f.flush()


if __name__=='__main__':
    main()
