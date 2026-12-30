"""Drop low bits of intermediate rank cutoffs while retaining a full final cutoff."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage278'))
from ranks import T,trial,both,read,packed,unique,tables

SHIFTS = (0,4,8,12,16)
with (ROOT.parent/'stage279/raw.csv').open() as f:
    PLANS = {int(r['ways']):list(map(int,r['plan'].split('-'))) for r in csv.DictReader(f)
             if r['delay']=='5' and r['policy']=='fit' and int(r['ways'])>=4}


@T.no_grad()
def run(seed):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    seq = both()[1][319:]
    totals = {(w,shift):[0,0,0] for w in PLANS for shift in SHIFTS}
    for v,z in tables(seq,model,q,s,index,codes,inv):
        keys = z.long()*2048-T.arange(2048)
        actual = keys.amax(-1)
        row = T.arange(len(z))
        for w,plan in PLANS.items():
            banks = 32//w
            top = keys.reshape(len(z),95,-1,banks).topk(w+1,dim=2).values
            ids = (-top[:,:,:w].flatten(2))%2048
            cuts = top[:,:,plan].amax(3)//2048
            assert cuts.min()>=-(1<<20) and cuts.max()<(1<<20)
            anchor = T.zeros(len(z),dtype=T.long)
            masks = T.tensor([[(1<<shift)-1]*(len(plan)-1)+[0] for shift in SHIFTS])
            collected = T.zeros((len(SHIFTS),3),dtype=T.long)
            widths = T.tensor(plan)*banks
            for t in range(1,95):
                bound = (v[:,t]-v[row,anchor]).amax(2).sum(1)
                best = keys[:,t].gather(1,ids[row,anchor]).cummax(1).values[:,widths-1]
                upper = (cuts[row,anchor][:,None,:] | masks)+bound[:,None,None]
                passed = best[:,None,:]//2048>upper
                assert T.all(~passed | (best[:,None,:]==actual[:,t,None,None]))
                live = (passed.cumsum(2)==0).sum(2).clamp_max(len(plan)-1)
                collected[:,0] += passed[:,:,-1].sum(0)
                collected[:,1] += widths[live].sum(0)
                collected[:,2] += (live+1).sum(0)
                anchor = T.where(passed[:,0,-1],anchor,t)
            for shift,counts in zip(SHIFTS,collected.tolist()):
                totals[w,shift] = [a+b for a,b in zip(totals[w,shift],counts)]
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for (w,shift),(skips,candidates,checks) in totals.items():
            bits = 21+(len(PLANS[w])-1)*(21-shift)
            t = len(seq)*95
            out.writerow([seed,w,shift,bits,t,skips,candidates,checks,(t-skips)*2944+candidates*8+checks*5])


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==len(SHIFTS)*len(PLANS) for p in parts)
        (ROOT/'raw.csv').write_text('seed,ways,shift,bits,tokens,skips,candidates,checks,cost\n'+''.join(parts))
