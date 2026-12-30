"""Train the two factors from zero output instead of truncating an existing bank."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage194'))
from factorize import T,features,examples,targets,read,restore,evaluate,int8
from exception import train


def main(seed):
    h,y,test = features()
    rows = [('stage124',test),('stage112',list(examples()))]
    ids,mask = targets(y)
    w = restore(*read(seed,128,4,188))
    with (ROOT/f'rows{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for k in (2,4,8,12,16,32):
            a,b = train(h,y,w,ids,mask,seed,4,k)
            (ROOT/f'{seed}_{k}.bin').write_bytes(T.cat([a.flatten(),b.flatten()]).numpy().astype('<f4').tobytes())
            for precision,delta in [('fp32',a@b),('int8',int8(a)@int8(b))]:
                model = w.clone()
                model[ids] += delta
                evaluate(out,[seed,precision,k],rows,model,mask)
            f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
