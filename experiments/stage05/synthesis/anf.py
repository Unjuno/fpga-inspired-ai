"""Fresh-seed exploratory follow-up: incremental GF(2) polynomial fitting."""
from run import *
from itertools import combinations
from collections import defaultdict
DEGREES=(1,2,3); NEW_SEEDS=tuple(range(100,112))
class Echelon:
    def __init__(self,d):self.d=d;self.low=(1<<d)-1;self.b={};self.bad=False;self.xors=0;self.rows=0
    def add(self,row,rhs):
        self.rows+=1;v=row|(int(rhs)<<self.d)
        while v&self.low:
            pivot=(v&self.low).bit_length()-1
            if pivot not in self.b:self.b[pivot]=v;return
            v^=self.b[pivot];self.xors+=1
        if v>>self.d:self.bad=True
    def solve(self):
        if self.bad:return None
        ans=0
        for pivot,row in sorted(self.b.items()):
            if ((row>>self.d)^((row&ans).bit_count()&1)):ans|=1<<pivot
        return ans

def features(n,d):return [sum(1<<i for i in comb) for k in range(d+1) for comb in combinations(range(n),k)]
def bitrow(i,features):return sum(1<<j for j,t in enumerate(features) if i&t==t)
def polynomial_predict(coeff,features,truth_masks):
    ans=0
    for j,tm in enumerate(truth_masks):
        if coeff>>j&1:ans^=tm
    return ans

def gate_cost(coeff,fs):
    # Constructive upper bound: share monomial prefixes, XOR all nonconstant terms; constant free.
    required=set();terms=0
    for j,t in enumerate(fs):
        if coeff>>j&1 and t:
            terms+=1
            while t.bit_count()>1:
                required.add(t);t^=1<<(t.bit_length()-1)
    return len(required)+max(terms-1,0)

def main():
    mask,base=inputs(N);rows=[];start=time.perf_counter();checks=0;validation=0
    fs={d:features(N,d) for d in DEGREES};design={d:[bitrow(i,fs[d]) for i in range(1<<N)] for d in DEGREES};tm={d:[mask_of(i for i in range(1<<N) if i&t==t) for t in fs[d]] for d in DEGREES}
    for fam in FAMILIES:
        for seed in NEW_SEEDS:
            truth,yt,pool,test,noise=make_target(fam,seed,base,mask);testmask=mask_of(test);states={d:Echelon(len(fs[d])) for d in DEGREES};recompute={d:0 for d in DEGREES};prev=0
            for n in BUDGETS:
                obs=mask_of(pool[:n]);fit=[]
                for d in DEGREES:
                    s=states[d];batch=Echelon(len(fs[d]));
                    for i in pool[prev:n]:s.add(design[d][i],(yt>>int(i))&1)
                    for i in pool[:n]:batch.add(design[d][i],(yt>>int(i))&1)
                    recompute[d]+=batch.xors
                    assert (s.b,s.bad,s.solve())==(batch.b,batch.bad,batch.solve());checks+=1
                    coeff=s.solve();rec=dict(family=fam,seed=seed,n=n,degree=d,rank=len(s.b),features=len(fs[d]),consistent=int(coeff is not None),unique=int(coeff is not None and len(s.b)==len(fs[d])),incremental_xors=s.xors,recompute_xors=recompute[d],selected=0)
                    if coeff is not None:
                        p=polynomial_predict(coeff,fs[d],tm[d]);assert ((p^yt)&obs)==0
                        assert all(((coeff&design[d][i]).bit_count()&1)==((p>>i)&1) for i in range(1<<N));validation+=1
                        rec.update(test_acc=1-((p^truth)&testmask).bit_count()/testmask.bit_count(),full_exact=int(p==truth),gate_upper=gate_cost(coeff,fs[d]))
                        fit.append(rec)
                    rows.append(rec)
                if fit:fit[0]['selected']=1
                prev=n
    # Independent enumeration of arbitrary small GF(2) equation systems (incl inconsistent).
    rng=np.random.default_rng(60123)
    for _ in range(500):
        d=int(rng.integers(1,9));pairs=[(int(rng.integers(0,1<<d)),int(rng.integers(0,2))) for _ in range(int(rng.integers(0,18)))]
        s=Echelon(d)
        for row,rhs in pairs:s.add(row,rhs)
        candidates=[x for x in range(1<<d) if all((row&x).bit_count()%2==rhs for row,rhs in pairs)]
        q=s.solve();assert (q is None)==(not candidates)
        if q is not None:assert q in candidates and len(candidates)==1<<(d-len(s.b))
    cols=['family','seed','n','degree','rank','features','consistent','unique','incremental_xors','recompute_xors','selected','test_acc','full_exact','gate_upper']
    with (HERE/'anf_raw.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(rows)
    meta=dict(rows=len(rows),incremental_batch_matches=checks,scalar_fit_checks=validation,independent_small_systems=500,seconds=time.perf_counter()-start,seeds=list(NEW_SEEDS))
    (HERE/'anf_checks.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
if __name__=='__main__':main()
