"""Compare one winner per address bank against the exact global shortlist."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage264'))
from certify import T,trial,both,read,packed,unique,tables

LAYOUTS = ('global','low','high','xor')


def select(keys,k,layout):
    if layout=='global':
        top = keys.topk(k+1).values
        return (-top[:,:,:k])%2048,top[:,:,k]//2048
    ids = T.arange(2048)
    banks = {'low':ids%k,'high':ids//(2048//k),'xor':(ids^(ids//k))%k}[layout]
    order = banks.argsort()
    assert T.all(banks.bincount()==2048//k)
    top = keys[:,:,order].reshape(*keys.shape[:2],k,-1).topk(2).values
    return (-top[:,:,:,0])%2048,top[:,:,:,1].amax(2)//2048


@T.no_grad()
def run(seed,root=ROOT,settings=None,selector=select):
    if settings is None:
        settings = [(k,m) for k in (16,32,64) for m in LAYOUTS]
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    _,rows = both()
    with (root/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for name,seq in [('earlier',rows[:319]),('newer',rows[319:])]:
            totals = {(k,m):[0,0] for k,m in settings}
            for v,z in tables(seq,model,q,s,index,codes,inv):
                keys = z.long()*2048-T.arange(2048)
                peak = keys.amax(-1)
                row = T.arange(len(z))
                for (k,mode),counts in totals.items():
                    ids,cut = selector(keys,k,mode)
                    anchor = T.zeros(len(z),dtype=T.long)
                    for t in range(1,95):
                        bound = (v[:,t]-v[row,anchor]).amax(2).sum(1)
                        best = keys[:,t].gather(1,ids[row,anchor]).amax(1)
                        passed = best//2048>cut[row,anchor]+bound
                        assert T.all(~passed | (best==peak[:,t]))
                        counts[0] += int(passed.sum())
                        counts[1] += int((best!=peak[:,t]).sum())
                        anchor = T.where(passed,anchor,t)
            for (k,mode),(skips,absent) in totals.items():
                t = len(seq)*95
                out.writerow([seed,name,k,mode,t,skips,absent,(t-skips)*2944+len(seq)*94*8*k])
            f.flush()


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==24 for p in parts)
        (ROOT/'raw.csv').write_text('seed,dataset,k,layout,tokens,skips,absent,words\n'+''.join(parts))
