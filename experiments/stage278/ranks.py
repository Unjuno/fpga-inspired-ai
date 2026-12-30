"""Measure earliest certified cumulative rank in a banked temporal shortlist."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage269'))
from partition import T,trial,both,read,packed,unique,tables

WAYS = (1,2,4,8,16,32)


@T.no_grad()
def run(seed):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    _,rows = both()
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for name,seq in [('earlier',rows[:319]),('newer',rows[319:])]:
            hist = {w:T.zeros(w+1,dtype=T.long) for w in WAYS}
            for v,z in tables(seq,model,q,s,index,codes,inv):
                keys = z.long()*2048-T.arange(2048)
                actual = keys.amax(-1)
                batch = T.arange(len(z))
                for w in WAYS:
                    banks = 32//w
                    top = keys.reshape(len(z),95,-1,banks).topk(w+1,dim=2).values
                    ids = (-top[:,:,:w].flatten(2))%2048
                    cuts = top[:,:,1:].amax(3)//2048
                    anchor = T.zeros(len(z),dtype=T.long)
                    for t in range(1,95):
                        bound = (v[:,t]-v[batch,anchor]).amax(2).sum(1)
                        scores = keys[:,t].gather(1,ids[batch,anchor])
                        best = scores.view(len(z),w,banks).amax(2).cummax(1).values
                        passed = best//2048>cuts[batch,anchor]+bound[:,None]
                        assert T.all(~passed | (best==actual[:,t,None]))
                        assert T.all(~passed[:,:-1] | passed[:,1:])
                        depth = w-passed.sum(1)+1
                        hist[w] += T.bincount(depth%(w+1),minlength=w+1)
                        anchor = T.where(passed[:,-1],anchor,t)
            for w in WAYS:
                assert int(hist[w].sum())==len(seq)*94
                for rank,n in enumerate(hist[w].tolist()):
                    out.writerow([seed,name,w,rank,n])
            f.flush()


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==2*sum(w+1 for w in WAYS) for p in parts)
        (ROOT/'raw.csv').write_text('seed,dataset,ways,first_rank,positions\n'+''.join(parts))
