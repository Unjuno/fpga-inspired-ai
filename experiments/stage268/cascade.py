"""Amortize one independent bound across successive candidate cutoffs."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage264'))
from certify import T,trial,both,read,packed,unique,tables

PLANS = ((32,),(64,),(128,),(256,),(4,16,32),(4,16,64),(4,16,64,128),(1,4,16,64,128,256))


@T.no_grad()
def run(seed):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    assert codes.size(1)==128
    _,rows = both()
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for name,seq in [('earlier',rows[:319]),('newer',rows[319:])]:
            totals = {plan:[0,0,0] for plan in PLANS}
            for v,z in tables(seq,model,q,s,index,codes,inv):
                keys = z.long()*2048-T.arange(2048)
                top = keys.topk(257).values
                ids = (-top[:,:,:256])%2048
                row = T.arange(len(z))
                for plan in PLANS:
                    anchor = T.zeros(len(z),dtype=T.long)
                    for t in range(1,95):
                        bound = (v[:,t]-v[row,anchor]).amax(2).sum(1)
                        shortlist = ids[row,anchor,:plan[-1]]
                        best = keys[:,t].gather(1,shortlist).cummax(1).values
                        active = T.ones(len(z),dtype=T.bool)
                        prev = 0
                        for k in plan:
                            count = int(active.sum())
                            totals[plan][1] += count*(k-prev)
                            totals[plan][2] += count
                            winner = best[:,k-1]
                            passed = active & (winner//2048>top[row,anchor,k]//2048+bound)
                            assert T.all(~passed | (winner==top[:,t,0]))
                            active &= ~passed
                            prev = k
                        totals[plan][0] += int((~active).sum())
                        anchor = T.where(active,t,anchor)
            for plan,(skips,candidates,checks) in totals.items():
                tokens = len(seq)*95
                out.writerow([seed,name,'-'.join(map(str,plan)),tokens,skips,candidates,checks,
                              (tokens-skips)*2944+8*candidates])
            f.flush()


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==2*len(PLANS) for p in parts)
        (ROOT/'raw.csv').write_text('seed,dataset,plan,tokens,skips,candidates,checks,words\n'+''.join(parts))
