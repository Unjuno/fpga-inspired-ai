"""Physical FFN compaction against matched static masks and dense baseline."""
import copy
import csv
from pathlib import Path
import random
import sys
import time
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage34'))
import trial
T = trial.T
T.set_num_threads(1)


class Narrow(T.nn.Module):
    def __init__(self, ff, keep):
        super().__init__()
        self.pack = T.nn.Linear(96,2*len(keep),bias=False)
        self.down = T.nn.Linear(len(keep),96,bias=False)
        self.pack.weight.copy_(ff.pack.weight[T.cat([keep,keep+192])])
        self.down.weight.copy_(ff.down.weight[:,keep])

    def forward(self,x):
        a,b = self.pack(x).chunk(2,-1)
        return self.down(T.nn.functional.silu(a)*b)


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    test = T.load(trial.R/'test.pt',weights_only=True)
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    layers = [b.ff.down for b in dense.blocks]
    samples = {p:[] for p in layers}
    def capture(p,args):
        samples[p].append(args[0].flatten(0,1))
    handles = [p.register_forward_pre_hook(capture) for p in layers]
    for x,_ in cal:
        dense(x)
    for h in handles:
        h.remove()
    variants = {'dense':dense}
    errors = {'dense':0.}
    for removed in (48,96):
        masked,compact = copy.deepcopy(dense),copy.deepcopy(dense)
        for i,p in enumerate(layers):
            score = T.cat(samples[p]).square().mean(0).view(-1,8).sum(1)
            keep = T.ones(24,dtype=T.bool)
            keep[score.topk(removed//8,largest=False).indices] = False
            keep = keep.repeat_interleave(8)
            masked.blocks[i].ff.down.weight[:,~keep] = 0
            compact.blocks[i].ff = Narrow(dense.blocks[i].ff,T.where(keep)[0])
        err = max(float((masked(x)-compact(x)).abs().max()) for x,_ in test)
        assert err<1e-4
        for label,m in [('masked',masked),('compact',compact)]:
            key = label+str(removed)
            variants[key] = m.eval()
            errors[key] = err
    nll = {k:trial.b.evaluate(m,test) for k,m in variants.items()}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('tokens repeat variant params max_pair_error nll ns'.split())
        for length in (1,16,96):
            x = cal[0][0][:1,:length].contiguous()
            for m in variants.values():
                for _ in range(5):
                    m(x)
            for rep in range(25):
                keys = list(variants)
                random.Random(rep+length).shuffle(keys)
                for key in keys:
                    m = variants[key]
                    start = time.perf_counter_ns()
                    for _ in range(20):
                        m(x)
                    ns = (time.perf_counter_ns()-start)/20
                    out.writerow([length,rep,key,sum(p.numel() for p in m.parameters()),
                                  errors[key],nll[key],ns])


if __name__=='__main__':
    main()
