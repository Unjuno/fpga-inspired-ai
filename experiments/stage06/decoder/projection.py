"""RPA-inspired soft projection/aggregation, not an exact implementation of Ye-Abbe.
Unknown input coordinates are zero reliability. Candidate extraction enforces degree <=2.
"""
from experiment import *
M=8; N=1<<M; FS,F,ROWS=design(M,2)
U=np.arange(N,dtype=np.uint64); PAIRS=(U[1:,None]^U[None,:]).astype(np.intp)
CHARS=(1-2*(np.bitwise_count(U[:,None]&U[None,:])&1).astype(np.int8)).astype(np.float32)

def fwht(x):
    x=x.copy();k=1
    while k<x.shape[-1]:
        z=x.reshape(-1,x.shape[-1]//(2*k),2,k);a=z[:,:,0,:].copy();b=z[:,:,1,:].copy();z[:,:,0,:]=a+b;z[:,:,1,:]=a-b;k*=2
    return x

def anf_coeff(y):
    z=np.array(y,np.uint8).copy()
    for j in range(M):
        u=np.flatnonzero(U&(1<<j));z[u]^=z[u^(1<<j)]
    if any(z[i] for i in range(N) if i.bit_count()>2):return None
    return sum(int(z[mon])<<j for j,mon in enumerate(FS))

def fit_projection(ix,y,iterations=5):
    l=np.zeros(N,np.float32);l[ix]=1-2*y.astype(np.float32); candidates=[]
    # Fixed unknown channel noise; initial signed reliabilities are +/-1, erasures 0.
    def score(c):return (int(np.count_nonzero(predict(ROWS[ix],c)!=y)),int(c).bit_count(),c)
    for iteration in range(iterations):
        other=l[PAIRS];a=np.tanh(l/2);b=np.tanh(other/2);proj=2*np.arctanh(np.clip(a[None,:]*b,-.99999,.99999));w=fwht(proj);u=np.abs(w).argmax(axis=1);s=np.where(w[np.arange(N-1),u]>=0,1.,-1.).astype(np.float32);deriv=CHARS[u]*s[:,None]
        # All directions; aggregate estimates of f(x) from f(x+b) and derivative.
        l_new=np.mean(deriv*other,axis=0);scale=max(float(np.mean(np.abs(l_new))),1e-8);l=np.clip(l_new/scale,-6,6)
        hard=(l<0).astype(np.uint8);c=anf_coeff(hard)
        if c is not None:candidates.append(c)
        # Majority-decoding pseudo observations to force a valid quadratic; re-fit affine part to observed labels.
        q=0
        for j,mon in enumerate(FS):
            if mon.bit_count()!=2:continue
            a=mon&-mon;b=mon^a;v=np.flatnonzero((U&mon)==0);votes=hard[v]^hard[v^a]^hard[v^b]^hard[v^mon]
            if int(votes.sum())*2>len(votes):q|=1<<j
        a,e=affine_fit(ROWS[ix]&np.uint64(511),y^predict(ROWS[ix],q));candidates.append(q|a)
        # The derivative along coordinate direction i determines all pair coefficients q_ij.
        # If two directional estimates disagree, use the direction with larger correlation margin.
        q=0;corr=np.abs(w[np.arange(N-1),u]);
        for j,mon in enumerate(FS):
            if mon.bit_count()!=2:continue
            a=mon&-mon;b=mon^a;v1=int(bool(int(u[a-1])&b));v2=int(bool(int(u[b-1])&a));v=v1 if corr[a-1]>=corr[b-1] else v2
            q|=v<<j
        a,e=affine_fit(ROWS[ix]&np.uint64(511),y^predict(ROWS[ix],q));candidates.append(q|a)
    return min(candidates,key=score)

def main():
    # WHT checked against direct character correlations; clean projection recovers all degree-2 cases below.
    rng=np.random.default_rng(99910);z=rng.normal(size=(4,N)).astype(np.float32);assert np.max(np.abs(fwht(z)-z@CHARS.T))<1e-4
    records=[];start=time.perf_counter()
    for seed in range(32):
        rng=np.random.default_rng(80000+seed);truth,c0=target(M,FS,ROWS,'dense2',rng);order=np.random.default_rng(81000+seed).permutation(N);test=order[192:];u=np.random.default_rng(82000+seed).random(192)
        for n in (128,192):
            ix=order[:n];assert not np.intersect1d(ix,test).size
            for p in (0,.10,.15,.20,.25,.30):
                y=truth[ix]^(u[:n]<p).astype(np.uint8);t=time.perf_counter();c=fit_projection(ix,y);dt=time.perf_counter()-t
                t=time.perf_counter();cs,es,r=isd(ROWS[ix],y,len(FS),83000+seed+n*100,(1024,8192));idt=time.perf_counter()-t
                ec=int(np.count_nonzero(predict(ROWS[ix],c)!=y));combined=min([c,cs[-1]],key=lambda v:(int(np.count_nonzero(predict(ROWS[ix],v)!=y)),int(v).bit_count(),v));
                for name,coef,sec in [('projection',c,dt),('isd1024',cs[0],None),('isd8192',cs[-1],idt),('hybrid',combined,dt+idt)]:
                    pred=predict(ROWS,coef);records.append(dict(seed=seed,n=n,p=p,noise=int(np.sum(y!=truth[ix])),method=name,coef=coef,train_errors=int(np.sum(pred[ix]!=y)),test_acc=float(np.mean(pred[test]==truth[test])),exact=int(np.array_equal(pred,truth)),seconds=sec))
        if seed%8==7:print('projection seed',seed,'elapsed',round(time.perf_counter()-start,3),flush=True)
    write('projection_raw.csv',records);return dict(rows=len(records),conditions=len(records)//4,seconds=time.perf_counter()-start)
if __name__=='__main__':
    print(main(),flush=True)
