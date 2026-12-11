import itertools,json
from fixed import *

def run_checks():
    rng=np.random.default_rng(66199);checks=0;cert=0;testrows=0
    # Independently enumerate every remaining low-bit combination for small dot products.
    for i in range(100):
        d=3;xb=3;q=np.array(list(itertools.product(range(8),repeat=d)),dtype=np.int64);w=rng.integers(-5,6,(3,d),dtype=np.int64);b=rng.integers(-5,6,3,dtype=np.int64)
        out,used=bitserial(q,w,b,xb,True);assert np.array_equal(out.argmax(1),(q@w.T+b).argmax(1));testrows+=len(q)
        for k in range(xb):
            R=(1<<k)-1;prefix=(q[rng.integers(len(q))]>>k)<<k;s=prefix@w.T+b
            offsets=np.array(list(itertools.product(range(R+1),repeat=d)),dtype=np.int64);scores=(prefix+offsets)@w.T+b
            for c in range(len(w)):
                for j in range(len(w)):
                    lb=int(s[c]-s[j]+R*np.minimum(w[c]-w[j],0).sum());assert lb==int((scores[:,c]-scores[:,j]).min());checks+=1
                if all(s[c]-s[j]+R*np.minimum(w[c]-w[j],0).sum()>0 for j in range(len(w)) if c!=j):assert np.all(scores.argmax(1)==c);cert+=1
        for g in [1,2,3]:da(q,w,b,xb,g);testrows+=len(q)
    return dict(exact_lower_bound_checks=checks,independent_certified_prefixes=cert,exhaustive_small_sample_checks=testrows)
if __name__=='__main__':
    r=run_checks();print(r);(P/'checks.json').write_text(json.dumps(r,indent=2))
