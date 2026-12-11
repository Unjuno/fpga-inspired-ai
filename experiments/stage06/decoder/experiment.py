import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'): os.environ[v]='1'
import ctypes as C, csv, json, sys, time, itertools, platform, math
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_info
P=Path(__file__).resolve().parent
LIB=C.CDLL(str(P/'decoder.so'))
U64=np.ctypeslib.ndpointer(dtype=np.uint64,flags='C_CONTIGUOUS'); U8=np.ctypeslib.ndpointer(dtype=np.uint8,flags='C_CONTIGUOUS'); I32=np.ctypeslib.ndpointer(dtype=np.int32,flags='C_CONTIGUOUS')
LIB.isd.argtypes=[U64,U8,C.c_int,C.c_int,C.c_uint64,C.c_int,I32,C.c_int,U64,I32,I32];LIB.isd.restype=C.c_int

def feats(m,r): return [sum(1<<i for i in S) for d in range(r+1) for S in itertools.combinations(range(m),d)]
def design(m,r):
    fs=feats(m,r); X=np.arange(1<<m,dtype=np.uint64); F=((X[:,None]&np.array(fs,np.uint64))==np.array(fs,np.uint64)).astype(np.uint8); rows=F.astype(np.uint64)@(np.uint64(1)<<np.arange(len(fs),dtype=np.uint64));return fs,F,rows

def solve(rows,y,k):
    b={};mask=(1<<k)-1;bad=False
    for v,t in zip(rows,y):
        z=int(v)|(int(t)<<k)
        while z&mask:
            p=(z&mask).bit_length()-1
            if p not in b:b[p]=z;break
            z^=b[p]
        else:bad|=bool(z>>k)
    c=0
    for p,z in sorted(b.items()):
        if ((z>>k)^((z&c).bit_count()&1)):c|=1<<p
    return None if bad else c,len(b)

def predict(rows,c):return np.bitwise_count(rows&np.uint64(c))&1

def exact_codebook(rows,k):
    masks=[sum(1<<int(i) for i,z in enumerate(rows) if int(z)>>j&1) for j in range(k)]; book=[0]
    for t in masks:book += [v^t for v in book]
    return np.array(book,dtype=np.uint64)

def pack(ix,y):return sum(1<<int(i) for i,t in zip(ix,y) if t)

def ml_small(book,obs,y):
    ds=np.bitwise_count((book^np.uint64(y))&np.uint64(obs)); c=int(ds.argmin());return c,int(ds[c]),int(np.count_nonzero(ds==ds[c]))

def isd(rows,y,k,seed,checkpoints=(128,1024)):
    ch=np.array(checkpoints,np.int32);cs=np.zeros(len(ch),np.uint64);es=np.zeros(len(ch),np.int32);rs=es.copy();a=LIB.isd(np.ascontiguousarray(rows,np.uint64),np.ascontiguousarray(y,np.uint8),len(y),k,seed,int(ch[-1]),ch,len(ch),cs,es,rs);assert a==len(ch);return [int(x) for x in cs],list(map(int,es)),list(map(int,rs))

def affine_fit(rows,y,k=9):
    cand=np.arange(1<<k,dtype=np.uint64); ds=np.count_nonzero((np.bitwise_count(cand[:,None]&rows[None,:])&1)!=y,axis=1);c=int(ds.argmin());return c,int(ds[c])

def majority_quadratic(m,fs,rows,ix,y):
    # Each 2D coordinate face gives a noisy measurement of the corresponding quadratic coefficient.
    z=np.full(1<<m,-1,np.int8);z[ix]=y;coef=0;count=[]
    for j,mon in enumerate(fs):
        if mon.bit_count()!=2:continue
        a=mon&-mon;b=mon^a;v=np.array([x for x in range(1<<m) if x&mon==0]);sq=z[np.array([v,v^a,v^b,v^mon]).T];ok=np.all(sq>=0,axis=1);votes=np.bitwise_xor.reduce(sq[ok],axis=1);count.append(len(votes))
        if int(votes.sum())*2>len(votes):coef|=1<<j
    residual=y^predict(rows[ix],coef);c,e=affine_fit(rows[ix]&np.uint64((1<<(m+1))-1),residual,m+1);return coef|c,e,float(np.mean(count))

def write(name,records):
    cols=list(dict.fromkeys(k for r in records for k in r));
    with (P/name).open('w') as f:w=csv.DictWriter(f,fieldnames=cols);w.writeheader();w.writerows(records)

def full_small():
    m=5;fs,F,rows=design(m,2);k=len(fs);book=exact_codebook(rows,k);assert len(np.unique(book))==1<<k
    min_dist=int(np.bitwise_count(book[1:]).min());assert min_dist==8
    rng=np.random.default_rng(51001); records=[];t=time.perf_counter()
    for n in (16,24,32):
        for e in (0,1,2,3,4,6,8):
            for seed in range(64):
                true=int(rng.integers(len(book)));ix=rng.choice(32,n,replace=False);test=np.setdiff1d(np.arange(32),ix);y=predict(rows[ix],true);y[rng.choice(n,e,replace=False)]^=1;obs=pack(ix,np.ones(n,np.uint8));yp=pack(ix,y);c,err,ties=ml_small(book,obs,yp);assert err==int(np.sum(predict(rows[ix],c)!=y));assert err<=e
                records.append(dict(n=n,errors=e,seed=seed,exact=int(c==true),unique=int(ties==1),ties=ties,train_errors=err,test_acc=float(np.mean(predict(rows[test],c)==predict(rows[test],true))) if len(test) else None))
    # Two words distance 8, midpoint at four flips, guaranteed ambiguity even with full observations.
    c=int(np.flatnonzero(np.bitwise_count(book)==8)[0]);support=[i for i in range(32) if (int(book[c])>>i)&1];y=pack(support[:4],np.ones(4,np.uint8));_,err,ties=ml_small(book,(1<<32)-1,y);assert err==4 and ties>=2
    assert all(r['exact'] and r['unique'] for r in records if r['n']==32 and r['errors']<=3)
    write('exact_small.csv',records);return dict(rows=len(records),minimum_distance=min_dist,midpoint_ties=ties,midpoint_error=err,seconds=time.perf_counter()-t)

def target(m,fs,rows,family,rng):
    if family=='affine': c=1<<int(rng.integers(1,m+1));c|=int(rng.integers(1<<(m+1)));return predict(rows,c),c
    if family=='sparse2':
        js=rng.choice(np.arange(m+1,len(fs)),3,replace=False);c=int(rng.integers(1<<(m+1)))|sum(1<<int(j) for j in js);return predict(rows,c),c
    if family=='dense2':
        c=int(rng.integers(1<<len(fs)))|(1<<(m+1));return predict(rows,c),c
    if family=='cubic':
        c=int(rng.integers(1<<len(fs)));mon=sum(1<<int(i) for i in rng.choice(m,3,replace=False));return predict(rows,c)^((np.arange(1<<m)&mon)==mon).astype(np.uint8),None
    raise ValueError(family)

def full_large():
    m=8;fs,F,rows=design(m,2);k=len(fs);X=F[:,1:m+1]; records=[];start=time.perf_counter();rngs=range(16);total=0
    for fam in ('affine','sparse2','dense2','cubic'):
        for seed in rngs:
            rng=np.random.default_rng(61000+seed);truth,c0=target(m,fs,rows,fam,rng);order=np.random.default_rng(62000+seed).permutation(256);test=order[192:];u=np.random.default_rng(63000+seed).random(192)
            for n in (64,128,192):
                ix=order[:n];assert not np.intersect1d(ix,test).size
                for p in (0,.05,.10,.20,.30):
                    y=truth[ix]^(u[:n]<p).astype(np.uint8);noise=int(np.count_nonzero(y!=truth[ix]));models={};timings={};rank=None
                    t=time.perf_counter();c,rank=solve(rows[ix],y,k);timings['strict']=time.perf_counter()-t;models['strict']=c
                    t=time.perf_counter();a,ea=affine_fit(rows[ix]&np.uint64(511),y);timings['affine_ml']=time.perf_counter()-t;models['affine_ml']=a
                    t=time.perf_counter();q,eq,faces=majority_quadratic(m,fs,rows,ix,y);timings['majority']=time.perf_counter()-t;models['majority']=q
                    t=time.perf_counter();cs,es,rr=isd(rows[ix],y,k,64000+seed+n*100);dt=time.perf_counter()-t;models['isd128'],models['isd1024']=cs;timings['isd1024']=dt
                    assert es[1]<=es[0];assert all(int(np.count_nonzero(predict(rows[ix],a0)!=y))==e0 for a0,e0 in zip(cs,es));assert int(np.count_nonzero(predict(rows[ix],q)!=y))==eq
                    # Combined decoder: choose best empirical fit. Nested affine candidate included.
                    cq=min([q,cs[-1],a],key=lambda c:(int(np.count_nonzero(predict(rows[ix],c)!=y)),int(c).bit_count(),c));models['combined']=cq
                    # Select degree using fixed two-part enumerative code with model bits and errors; no test labels or true noise used.
                    def score(c,k0):
                        e=int(np.count_nonzero(predict(rows[ix],c)!=y));return k0+math.log2(math.comb(n,e)) if 2*e<=n else float('inf')
                    models['selected']=min([(a,9),(cq,37)],key=lambda z:score(*z))[0]
                    for method,coef in models.items():
                        pr=None if coef is None else predict(rows,coef);records.append(dict(family=fam,seed=seed,n=n,p=p,noise=noise,method=method,rank=rank,coef=coef,degree=(None if coef is None else (2 if coef>>9 else 1 if coef>>1 else 0)),train_errors=None if pr is None else int(np.count_nonzero(pr[ix]!=y)),test_acc=None if pr is None else float(np.mean(pr[test]==truth[test])),full_exact=None if pr is None else int(np.array_equal(pr,truth)),seconds=timings.get(method),faces=faces if method=='majority' else None))
                    for method,clf,Z in [('tree',DecisionTreeClassifier(random_state=seed),X),('forest',RandomForestClassifier(n_estimators=32,random_state=seed,n_jobs=1),X),('logistic2',LogisticRegression(max_iter=300,C=1),F[:,1:])]:
                        t=time.perf_counter();
                        if len(np.unique(y))<2:pr=np.repeat(y[0],256)
                        else:clf.fit(Z[ix],y);pr=clf.predict(Z)
                        records.append(dict(family=fam,seed=seed,n=n,p=p,noise=noise,method=method,train_errors=int(np.count_nonzero(pr[ix]!=y)),test_acc=float(np.mean(pr[test]==truth[test])),full_exact=int(np.array_equal(pr,truth)),seconds=time.perf_counter()-t))
                    total+=1
        print(fam,total,round(time.perf_counter()-start,3),flush=True)
    write('raw.csv',records);return dict(conditions=total,rows=len(records),seconds=time.perf_counter()-start)

def checks():
    rng=np.random.default_rng(51002); checks=0
    # ISD on clean full-rank random systems and compare against Python exhaustive enumeration.
    for k in range(1,9):
        for _ in range(20):
            rr=np.concatenate([np.uint64(1)<<np.arange(k,dtype=np.uint64),rng.integers(0,1<<k,20,dtype=np.uint64)]);c=int(rng.integers(1<<k));y=predict(rr,c);co,ee,rank=isd(rr,y,k,123,(1,16));assert co==[c,c] and ee==[0,0] and rank==[k,k];checks+=1
    # For 3-variable quadratic functions, check ISD error scores against independent enumerated lower bound.
    fs,F,rr=design(3,2);book=exact_codebook(rr,len(fs));opt=0
    for seed in range(100):
        y=rng.integers(0,2,8,dtype=np.uint8);c,e,_=ml_small(book,255,pack(range(8),y));co,ee,_=isd(rr,y,len(fs),seed,(128,1024));assert ee[-1]>=e;opt+=int(ee[-1]==e)
    return dict(clean_solver_checks=checks,small_noisy_optimal=opt,small_noisy_cases=100)

if __name__=='__main__':
    meta=dict(python=sys.version,numpy=np.__version__,cpu=platform.machine(),checks=checks(),small=full_small(),large=full_large(),threads=threadpool_info());(P/'meta.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
