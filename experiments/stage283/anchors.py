"""Use a FIFO of prior full scans and prioritize low certified upper bounds."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage282'))
from constrained import mask
from greedy import T,trial,both,read,packed,unique,inputs,score,PLAN

POLICIES = ('recent','best2','best4','retry2','retry4')
MODES = ('reference','greedy','full3')


class Cache:
    def __init__(self,policy,n):
        self.size = 1 if policy=='recent' else int(policy[-1])
        self.tries = self.size if policy.startswith('retry') else 1
        self.v = T.zeros(n,self.size,24,16,dtype=T.int32)
        self.ids = T.zeros(n,self.size,32,dtype=T.long)
        self.cuts = T.zeros(n,self.size,4,dtype=T.long)
        self.count = T.zeros(n,dtype=T.long)
        self.row = T.arange(n)
        self.stats = T.zeros(n,6,dtype=T.long)

    def priority(self,current,seq,hidden):
        available = T.arange(self.size)<self.count[:,None]
        delta = (current[:,None]-self.v).amax(-1).sum(-1)
        priority = (self.cuts[:,:,-1]+delta).masked_fill(~available,1<<50)
        self.stats[:,0] += available.sum(1)
        return priority.argsort(dim=1,stable=True),available,delta

    def remember(self,live,slot,seq,hidden):
        pass

    def step(self,current,keys,top,first,seq,hidden):
        live = T.ones(len(keys),dtype=T.bool)
        if not first:
            order,available,delta = self.priority(current,seq,hidden)
            for j in range(self.tries):
                ix = order[:,j]
                attempt = live & available[self.row,ix]
                if not attempt.any():
                    break
                candidates = self.ids[self.row,ix]
                best = keys.gather(1,candidates).cummax(1).values[:,[k-1 for k in PLAN]]
                if delta is None:
                    bound = (current-self.v[self.row,ix]).amax(-1).sum(-1)
                else:
                    bound = delta[self.row,ix]
                upper = self.cuts[self.row,ix]+bound[:,None]
                passed = (best//2048>upper) & attempt[:,None]
                assert T.all(~passed | (best==keys.amax(1)[:,None]))
                check = (4-passed.sum(1)).clamp_max(3)
                self.stats[:,1] += attempt*T.tensor(PLAN)[check]
                self.stats[:,2] += attempt*(check+1)
                self.stats[:,3] += passed[:,-1]
                self.stats[:,4] += passed[:,-1] & (j>0)
                self.stats[:,5] += attempt
                live &= ~passed[:,-1]
        # Replace only on a full scan. Slots are FIFO, ties use lower physical slot.
        slot = self.count[live]%self.size
        self.v[live,slot] = current[live]
        self.ids[live,slot] = (-top[live,:32])%2048
        self.cuts[live,slot] = top[live][:,PLAN]//2048
        self.cuts[live,slot,:3] |= 255
        self.remember(live,slot,seq,hidden)
        self.count += live


@T.no_grad()
def run(seed,root=ROOT,policies=POLICIES,factory=Cache,dataset=both):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    names,rows = dataset()
    with (root/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for offset in range(0,len(rows),64):
            batch = rows[offset:offset+64]
            for mode in MODES:
                seq = batch[:,:64]
                caches = {p:factory(p,len(seq)) for p in policies}
                for t in range(32):
                    h = model.emb(seq)
                    for block in model.blocks:
                        h = block(h)
                    hidden = model.norm(h[:,-1])
                    v = inputs(hidden,q,s)[2]
                    z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
                    keys = z.long()*2048-T.arange(2048)
                    top = keys.topk(33).values
                    if mode=='full3':
                        mask(mode,seq[:,64:],keys)
                    for cache in caches.values():
                        cache.step(v.transpose(0,1),keys,top,t==0,seq,hidden)
                    feed = batch[:,64+t] if mode=='reference' else (-keys.amax(1))%2048
                    seq = T.cat((seq,feed[:,None]),1)
                for p,cache in caches.items():
                    for i,stats in enumerate(cache.stats.tolist()):
                        bounds,candidates,checks,skips,rescued,tries = stats
                        out.writerow([seed,mode,*names[offset+i],p,*stats,
                                      (32-skips)*2944+8*candidates+5*checks])
            f.flush()


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==643*len(MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
