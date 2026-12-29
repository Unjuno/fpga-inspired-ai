"""Reserve the last three groups for a unique output ID."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage173'))
from generalize import T,features,fit,restore,report,examples,encode
from learn import train_routes


def main():
    h,y,test = features()
    transfer = list(examples())
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k dataset input tokens correct flips nll kl'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            c,ids = train_routes(h,y,seed,4,reserve=True)
            buf = c.numpy().astype('<f4').tobytes()+encode(ids[:21],4)
            (ROOT/f'head_{seed}.bin').write_bytes(buf)
            for label,rows in [('stage124',test),('stage112',transfer)]:
                report(out,seed,16,label,rows,w,restore(c,ids))
            f.flush()


if __name__=='__main__':
    main()
