"""Use cheap history or activation signatures before fetching one full anchor."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage283'))
from anchors import Cache,T,run,MODES

POLICIES = ('last4','token4','suffix4','sign4','byte4')


class Tagged(Cache):
    def __init__(self,policy,n):
        super().__init__(policy,n)
        self.mode = policy[:-1]
        self.tags = T.zeros(n,self.size,96 if self.mode in ('sign','byte') else 3,dtype=T.int32)
        self.age = T.full((n,self.size),-1,dtype=T.long)

    def signature(self,seq,hidden):
        if self.mode=='sign':
            return (hidden>=0).int()
        if self.mode=='byte':
            return (hidden/(hidden.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
        return seq[:,-3:].int()

    def priority(self,current,seq,hidden):
        sig = self.signature(seq,hidden)[:,None]
        if self.mode=='last':
            distance = T.zeros_like(self.age)
        elif self.mode=='token':
            distance = (sig[:,:,-1]!=self.tags[:,:,-1]).long()
        elif self.mode=='suffix':
            distance = 3-(sig==self.tags).flip(-1).cumprod(-1).sum(-1)
        else:
            distance = (sig-self.tags).abs().sum(-1)
        valid = self.age>=0
        ix = (32*distance-self.age).masked_fill(~valid,1<<50).argmin(1)
        self.stats[:,0] += 1
        return ix[:,None],valid,None

    def remember(self,live,slot,seq,hidden):
        self.tags[live,slot] = self.signature(seq,hidden)[live]
        self.age[live,slot] = self.count[live]


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]),ROOT,POLICIES,Tagged)
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==643*len(MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
