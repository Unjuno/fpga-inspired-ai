"""Incremental Boolean DAG synthesis: CPU-only exploratory experiment."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[k]='1'
import csv,json,time,sys,heapq,platform
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
HERE=Path(__file__).resolve().parent
N=8; BUDGETS=(32,64,96,128); SEEDS=tuple(range(12)); WIDTH=12; MAX_GATES=8
FAMILIES=('shallow','mux','overlap','shared','parity6','random','shallow_noise10','overlap_noise10')
OPS=('and','a_and_not_b','not_a_and_b','nor','xor')
def inputs(n):return (1<<(1<<n))-1,tuple(sum(1<<i for i in range(1<<n) if i>>j&1) for j in range(n))
def gate(a,b,op,mask):
    if op==0:return a&b
    if op==1:return a&(mask^b)
    if op==2:return (mask^a)&b
    if op==3:return mask^(a|b)
    if op==4:return a^b
    raise ValueError(op)
@dataclass(frozen=True)
class Model:
    gates:tuple=()
    out:int=-1
    invert:bool=False
def evaluate(m,base,mask):
    vals=list(base)
    for a,b,op in m.gates:vals.append(gate(vals[a],vals[b],op,mask))
    v=vals[m.out] if m.out>=0 else 0
    return mask^v if m.invert else v
def scalar(m,x,n):
    vals=[(x>>j)&1 for j in range(n)]
    for a,b,op in m.gates:
        u,v=vals[a],vals[b];vals.append((u&v,u&(1-v),(1-u)&v,1-(u|v),u^v)[op])
    return (vals[m.out] if m.out>=0 else 0)^m.invert
def prune(gates,out,inv,n):
    live=set();stack=[out]
    while stack:
        i=stack.pop()
        if i<n or i in live:continue
        live.add(i);a,b,_=gates[i-n];stack.extend((a,b))
    mapping={i:i for i in range(n)};new=[]
    for i in sorted(live):
        a,b,op=gates[i-n];mapping[i]=n+len(new);new.append((mapping[a],mapping[b],op))
    return Model(tuple(new),mapping[out] if out>=0 else -1,bool(inv))
def graph_stats(m,n):
    depths=[0]*n;uses=[0]*(n+len(m.gates))
    for a,b,_ in m.gates:depths.append(1+max(depths[a],depths[b]));uses[a]+=1;uses[b]+=1
    return len(m.gates),depths[m.out] if m.out>=0 else 0,sum(u>=2 for u in uses[n:])
def search(obs,y,base,mask,max_gates=MAX_GATES,width=WIDTH,seed=Model()):
    """Beam heuristic. Labels are masked to observation set before search.
    Five nontrivial two-input functions modulo complemented output; complements free.
    Last output dedup on observed rows, not on held-out labels or outputs.
    """
    n=len(base);nobs=obs.bit_count();y&=obs;vals=list(base);anc=[0]*n
    for i,(a,b,op) in enumerate(seed.gates):vals.append(gate(vals[a],vals[b],op,mask));anc.append(anc[a]|anc[b]|(1<<i))
    def error(v):
        d=((v^y)&obs).bit_count();return min(d,nobs-d),d>nobs-d
    err,inv=error(0);best=(err,0);model=Model((),-1,inv)
    for i,v in enumerate(vals):
        err,inv=error(v);key=(err,anc[i].bit_count())
        if key<best:best=key;model=prune(seed.gates,i,inv,n)
    evaluations=expanded=layers=0
    if best[0]==0:return model,best[0],0,0,0
    beam=[(seed.gates,tuple(vals),tuple(anc))]
    for depth in range(len(seed.gates),max_gates):
        heap=[];seen=set();order=0;layers+=1
        for gates,vals,anc in beam:
            expanded+=1;existing={min(v&obs,obs^(v&obs)) for v in vals}|{0}
            for b in range(1,len(vals)):
                vb=vals[b]
                for a in range(b):
                    va=vals[a];dep=anc[a]|anc[b]|(1<<depth);live=dep.bit_count()
                    for op in range(5):
                        evaluations+=1;v=gate(va,vb,op,mask);z=v&obs;canon=min(z,obs^z)
                        if canon in existing:continue
                        d=(z^y).bit_count();err=min(d,nobs-d);inv=d>nobs-d;key=(err,live)
                        if key<best:best=key;model=prune(gates+((a,b,op),),len(vals),inv,n)
                        if canon in seen:continue
                        seen.add(canon);order+=1;rank=(-err,-live,-order)
                        if len(heap)<width or rank>heap[0][0]:
                            item=(rank,(gates+((a,b,op),),vals+(v,),anc+(dep,)))
                            if len(heap)<width:heapq.heappush(heap,item)
                            else:heapq.heapreplace(heap,item)
        if best[0]==0 or not heap:break
        beam=[s for _,s in sorted(heap,reverse=True)]
    assert ((evaluate(model,base,mask)^y)&obs).bit_count()==best[0]
    assert len(model.gates)==best[1] and len(model.gates)<=max_gates
    return model,best[0],evaluations,expanded,layers
def timed_search(*args,**kw):
    t=time.perf_counter();m,e,c,s,l=search(*args,**kw);return m,e,c,s,l,time.perf_counter()-t
def mask_of(indices):return sum(1<<int(i) for i in indices)
def make_target(family,seed,base,mask):
    rng=np.random.default_rng(87001+seed);perm=rng.permutation(len(base));pol=rng.integers(0,2,len(base));a,b,c,d,e,f,g,h=[base[i]^(mask if p else 0) for i,p in zip(perm,pol)]
    kind=family.split('_noise')[0]
    if kind=='shallow':y=(a&b)^c
    elif kind=='mux':y=(a&(b^c))|((mask^a)&(d^e))
    elif kind=='overlap':y=((a^b)&(c|d))^(b&e)
    elif kind=='shared':
        s=a^b;y=((s&c)^(s|d))^(e&f)
    elif kind=='parity6':y=a^b^c^d^e^f
    elif kind=='random':y=mask_of(rng.choice(1<<len(base),size=(1<<len(base))//2,replace=False))
    else:raise ValueError(family)
    order=np.random.default_rng(99000+seed).permutation(1<<len(base));pool=order[:128];test=order[128:];noise=0
    if '_noise' in family:noise=mask_of(pool[np.random.default_rng(120000+seed).random(len(pool))<.10])
    return y,y^noise,pool,test,noise
def record(family,seed,n,method,m,e,c,s,l,dt,obs,truth,testmask,base,mask,cumulative,ct,fallback=False):
    pred=evaluate(m,base,mask);cost,depth,shared=graph_stats(m,len(base))
    assert all(scalar(m,i,len(base))==((pred>>i)&1) for i in range(1<<len(base)))
    return dict(family=family,seed=seed,n=n,method=method,train_errors=e,test_acc=1-((pred^truth)&testmask).bit_count()/testmask.bit_count(),full_exact=int(pred==truth),gates=cost,depth=depth,shared_nodes=shared,candidates=c,cumulative_candidates=cumulative,states=s,layers=l,seconds=dt,cumulative_seconds=ct,fallback=int(fallback),model=json.dumps({'gates':m.gates,'out':m.out,'invert':m.invert},separators=(',',':')))
def run():
    mask,base=inputs(N);rows=[];t0=time.perf_counter();X=np.array([[(i>>j)&1 for j in range(N)] for i in range(1<<N)],dtype=np.uint8)
    for fam in FAMILIES:
        for seed in SEEDS:
            truth,train_truth,pool,test,noise=make_target(fam,seed,base,mask);testmask=mask_of(test);assert not (mask_of(pool)&testmask)
            Y=np.array([(train_truth>>i)&1 for i in range(1<<N)],dtype=np.uint8);Yclean=np.array([(truth>>i)&1 for i in range(1<<N)],dtype=np.uint8)
            current={k:Model() for k in ('restart','local','hybrid')};totals={k:[0,0.] for k in current}
            for j,n in enumerate(BUDGETS):
                ix=pool[:n];obs=mask_of(ix);yt=train_truth&obs;restart=timed_search(obs,yt,base,mask)
                if j==0:local=hybrid=restart;fallback=False
                else:
                    local=timed_search(obs,yt,base,mask,seed=current['local'])
                    h=local if current['local']==current['hybrid'] else timed_search(obs,yt,base,mask,seed=current['hybrid'])
                    fallback=h[1]!=0
                    if fallback:
                        winner=restart if (restart[1],len(restart[0].gates))<(h[1],len(h[0].gates)) else h
                        hybrid=(winner[0],winner[1],h[2]+restart[2],h[3]+restart[3],h[4]+restart[4],h[5]+restart[5])
                    else:hybrid=h
                for method,res in [('restart',restart),('local',local),('hybrid',hybrid)]:
                    m,e,c,s,l,dt=res;current[method]=m;totals[method][0]+=c;totals[method][1]+=dt
                    assert e==((evaluate(m,base,mask)^yt)&obs).bit_count()
                    rows.append(record(fam,seed,n,method,m,e,c,s,l,dt,obs,truth,testmask,base,mask,*totals[method],fallback=(method=='hybrid' and fallback)))
                for method,clf in [('tree',DecisionTreeClassifier(random_state=seed)),('forest',RandomForestClassifier(n_estimators=32,random_state=seed,n_jobs=1))]:
                    t=time.perf_counter();clf.fit(X[ix],Y[ix]);dt=time.perf_counter()-t;p=clf.predict(X)
                    rows.append(dict(family=fam,seed=seed,n=n,method=method,train_errors=int(np.sum(p[ix]!=Y[ix])),test_acc=float(np.mean(p[test]==Yclean[test])),full_exact=int(np.all(p==Yclean)),seconds=dt))
        print(f'{fam}: {len(rows)} rows, elapsed {time.perf_counter()-t0:.2f}s',flush=True)
    keys=list(rows[0]);assert all(set(r)<=set(keys) for r in rows)
    with (HERE/'raw.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    return rows,time.perf_counter()-t0
if __name__=='__main__':
    rows,wall=run();print(f'DONE {len(rows)} rows wall={wall:.3f}s',flush=True)
    (HERE/'environment.json').write_text(json.dumps(dict(python=sys.version,numpy=np.__version__,sklearn=__import__('sklearn').__version__,platform=platform.platform(),cpu=next((l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),'unknown'),requested_threads=1,wall_seconds=wall,beam_width=WIDTH,max_gates=MAX_GATES,seeds=list(SEEDS),budgets=list(BUDGETS)),indent=2))
