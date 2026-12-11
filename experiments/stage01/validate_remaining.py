#!/usr/bin/env python3
"""Twenty-six additional independent CPU principle tests. No physical synthesis."""
from validate import *
from collections import deque
from sympy.logic.inference import satisfiable

def a01():
    X=bits(4); rows=[]
    for seed in range(20):
        y=np.random.default_rng(seed).integers(0,2,len(X)); table=np.empty(16,int); table[X@np.array([8,4,2,1])]=y
        pred=table[X@np.array([8,4,2,1])]; assert exact(pred,y)
        p=LogisticRegression(C=100,max_iter=300).fit(X,y).predict(X) if len(np.unique(y))==2 else y
        rows.append(float(np.mean(p==y)))
    return mk('PASS',random_truth_tables=20,inputs_per_table=16,lut_bits=16,lut_fit_accuracy=1.,linear_fit_accuracy=stats(rows),unseen_inputs=0)

def a03():
    # Convex relaxation of selecting one of all 16 two-input gates; optimize MSE.
    gates=bits(4).astype(float); chosen=[]; losses=[]
    for i,y in enumerate(gates):
        z=np.random.default_rng(i).normal(0,.1,16)
        for _ in range(400):
            p=np.exp(z-z.max()); p/=p.sum(); pred=p@gates; g=2*(gates@(pred-y))/4; z-=3*p*(g-p@g)
        p=np.exp(z-z.max()); p/=p.sum(); chosen.append(int(p.argmax())); losses.append(float(np.mean((p@gates-y)**2)))
    return mk('PASS' if chosen==list(range(16)) else 'FAIL',gate_types=16,discrete_gates_recovered=sum(i==j for i,j in enumerate(chosen)),soft_mse=stats(losses),iterations=400,all_truth_rows_in_training=True)

def a04():
    X=bits(5); y=np.where(X[:,0],X[:,2],X[:,1]); cases=list(it.permutations(range(5),3)); preds=np.stack([np.where(X[:,s],X[:,b],X[:,a]) for s,a,b in cases]); rows=[]
    for seed in range(20):
        perm=np.random.default_rng(seed).permutation(32); tr,te=perm[:16],perm[16:]; match=np.flatnonzero(np.all(preds[:,tr]==y[tr],axis=1)); acc=np.mean(preds[match[0],te]==y[te]); rows.append((float(acc),len(match)))
    return mk('PASS' if med([r[0] for r in rows])>=.95 else 'FAIL',candidate_muxes=len(cases),train_inputs=16,test_inputs=16,test_accuracy=stats([r[0] for r in rows]),matching_candidates=stats([r[1] for r in rows]),trials=rows)

def a05():
    a,b=np.indices((256,256)); a=a.ravel(); b=b.ravel(); A=(a[:,None]>>np.arange(8))&1; B=(b[:,None]>>np.arange(8))&1
    p=A^B; g=A&B; gp=g.copy(); pp=p.copy(); stages=0
    for k in [1,2,4]:
        gp[:,k:]=gp[:,k:]|(pp[:,k:]&gp[:,:-k]); pp[:,k:]=pp[:,k:]&pp[:,:-k]; stages+=1
    c=np.column_stack([np.zeros(len(a),int),gp]); result=((p^c[:,:8])@2**np.arange(8))+256*c[:,8]; assert exact(result,a+b)
    return mk('PASS',input_pairs=len(a),operand_bits=8,ripple_carry_dependency_steps=8,prefix_combining_stages=stages,exact_addition=True,physical_carry_chain_tested=False)

def a08():
    def run(seq,t,o):
        s=0
        for x in seq:s=t[2*s+x]
        return o[s]
    train=[s for n in range(4) for s in it.product([0,1],repeat=n)]; test=[s for n in range(4,13) for s in it.product([0,1],repeat=n)]; cand=[]
    for t in it.product([0,1],repeat=4):
        for o in it.product([0,1],repeat=2):
            if all(run(s,t,o)==sum(s)%2 for s in train):cand.append((t,o))
    correct=[sum(run(s,t,o)==sum(s)%2 for s in test) for t,o in cand]; assert cand
    return mk('PASS' if all(c==len(test) for c in correct) else 'FAIL',candidate_fsms=64,matching_fsms=len(cand),training_sequences=len(train),test_sequences=len(test),test_correct=correct,state_count=2,test_max_length=12)

def b02():
    rng=np.random.default_rng(0); X=bits(4); vals=dict(zip('abcd',X.T)); vals.update({'0':np.zeros(len(X),int),'1':np.ones(len(X),int)})
    def gen(d):
        if d==0 or rng.random()<.25:return str(rng.choice(list('abcd01')))
        return (str(rng.choice(['and','or','xor'])),gen(d-1),gen(d-1))
    def ev(t):return vals[t] if isinstance(t,str) else op(t[0],ev(t[1]),ev(t[2]))
    def count(t):return 0 if isinstance(t,str) else 1+count(t[1])+count(t[2])
    def simp(t):
        if isinstance(t,str):return t
        g,a,b=t; a,b=simp(a),simp(b)
        if a in ('0','1') and b in ('0','1'):return str(int(op(g,int(a),int(b))))
        if g=='and':
            if '0' in (a,b):return '0'
            if '1' in (a,b):return b if a=='1' else a
        if g=='or':
            if '1' in (a,b):return '1'
            if '0' in (a,b):return b if a=='0' else a
        if g=='xor' and '0' in (a,b):return b if a=='0' else a
        return g,a,b
    cases=[gen(5) for _ in range(100)]; new=[simp(t) for t in cases]; assert all(exact(ev(a),ev(b)) for a,b in zip(cases,new)); old=sum(map(count,cases)); after=sum(map(count,new)); return mk('PASS' if after<old else 'FAIL',circuits=100,truth_inputs_each=16,gates_before=old,gates_after=after,reduction=1-after/old)

def b05():
    X=np.random.default_rng(0).integers(0,2,(4096,32)); a=X[:,0].copy()
    for i in range(1,32):a^=X[:,i]
    z=X.copy(); levels=0
    while z.shape[1]>1:z=z[:,::2]^z[:,1::2]; levels+=1
    assert exact(a,z[:,0]); return mk('PASS',samples=4096,inputs_per_sample=32,gates_before=31,gates_after=31,depth_before=31,depth_after=levels)

def b06():
    a,b,c,d=bits(4).T; before=np.stack([(a&b)|(a&c),(d&b)|(d&c)]); shared=b|c; after=np.stack([a&shared,d&shared]); assert exact(before,after)
    return mk('PASS',outputs=2,equivalent_inputs=16,baseline_unique_gates=6,factored_shared_gates=3,constructed_example=True)

def b08():
    X=bits(8); w=np.array([8,6,4,2,1,1,1,1]); y=X@w>=13; best=None
    for mask in bits(8):
        score=X@(w*mask)
        for t in range(int((w*mask).sum())+2):
            p=score>=t; err=float(np.mean(y!=p)); key=(int(mask.sum()),err,t)
            if err<=.05 and (best is None or key<best[0]):best=(key,mask,p)
    key,mask,p=best; boundary=np.abs(X@w-13)<=1
    return mk('PASS' if key[0]<8 else 'FAIL',truth_inputs=256,baseline_weight_terms=8,optimized_weight_terms=key[0],uniform_disagreement=key[1],threshold=key[2],kept_mask=mask.tolist(),near_boundary_disagreement=float(np.mean(y[boundary]!=p[boundary])),near_boundary_count=int(boundary.sum()),full_distribution_known=True)

def c01():
    rows=[]
    for seed in range(20):
        rng=np.random.default_rng(seed); X=rng.normal(size=(1104,32)); support=rng.choice(32,4,replace=False); w=np.zeros(32); w[support]=rng.choice([-1.,1.],4)*rng.uniform(1,2,4); y=X@w+rng.normal(0,.6,len(X)); tr=X[:80]; z=y[:80]; te=X[80:]; yt=y[80:]
        idx=np.argsort(np.abs(tr.T@z))[-4:]; a=np.linalg.lstsq(tr,z,rcond=None)[0]; b=np.linalg.lstsq(tr[:,idx],z,rcond=None)[0]; rows.append((float(np.sqrt(np.mean((te@a-yt)**2))),float(np.sqrt(np.mean((te[:,idx]@b-yt)**2))),len(set(idx)&set(support))))
    return mk('PASS' if med([r[1]-r[0] for r in rows])<0 else 'FAIL',train_n=80,test_n=1024,dense_edges=32,selected_edges=4,dense_rmse=stats([r[0] for r in rows]),sparse_rmse=stats([r[1] for r in rows]),support_recovered=stats([r[2] for r in rows]),trials=rows)

def c02():
    coords=np.array(list(it.product(range(4),repeat=2))); e=np.array([(i,j) for i,j in it.combinations(range(16),2) if np.abs(coords[i]-coords[j]).sum()==1]); complete=np.array(list(it.combinations(range(16),2)))
    def cost(p,edges):return int(np.abs(p[edges[:,0]]-p[edges[:,1]]).sum())
    rows=[]
    for seed in range(10):
        rng=np.random.default_rng(seed); p=coords[rng.permutation(16)].copy(); a=cost(p,e); all_a=cost(p,complete)
        for _ in range(2000):
            i,j=rng.choice(16,2,replace=False); p[[i,j]]=p[[j,i]]
            if cost(p,e)>a:p[[i,j]]=p[[j,i]]
            else:a=cost(p,e)
        assert cost(p,complete)==all_a; rng2=np.random.default_rng(seed); start=cost(coords[rng2.permutation(16)],e); rows.append((start,a,1-a/start))
    return mk('PASS' if med([r[2] for r in rows])>.2 else 'FAIL',nodes=16,local_edges=len(e),cost='Manhattan wirelength in grid units',wirelength_before=stats([r[0] for r in rows]),wirelength_after=stats([r[1] for r in rows]),reduction=stats([r[2] for r in rows]),complete_graph_invariant=True,trials=rows)

def c03():
    rows=[]
    for seed in range(20):
        rng=np.random.default_rng(seed); X=rng.normal(size=(560,16)); w=np.zeros((16,8));
        for j in range(8):
            ii=rng.choice(16,3,replace=False); w[ii,j]=rng.choice([-1.,1.],3)*rng.uniform(1,2,3)
        y=X@w+rng.normal(0,.8,(len(X),8)); tr=X[:48]; z=y[:48]; te=X[48:]; yt=y[48:]; a=np.linalg.lstsq(tr,z,rcond=None)[0]; b=np.zeros_like(a)
        for j in range(8):
            idx=[]; res=z[:,j].copy()
            for _ in range(3):
                scores=np.abs(tr.T@res)/np.linalg.norm(tr,axis=0); scores[idx]=-1; idx.append(int(scores.argmax())); beta=np.linalg.lstsq(tr[:,idx],z[:,j],rcond=None)[0]; res=z[:,j]-tr[:,idx]@beta
            b[idx,j]=beta
        rows.append((float(np.sqrt(np.mean((te@a-yt)**2))),float(np.sqrt(np.mean((te@b-yt)**2)))))
    return mk('PASS' if med([r[1]-r[0] for r in rows])<0 else 'FAIL',train_n=48,test_n=512,dense_edges=128,sparse_edges=24,max_fan_in=3,dense_rmse=stats([r[0] for r in rows]),sparse_rmse=stats([r[1] for r in rows]),trials=rows)

def c04():
    X=np.random.default_rng(0).integers(-128,128,(4096,8,16)); ref=X.sum((1,2)); out=X.sum(2).sum(1); assert exact(ref,out)
    return mk('PASS',samples=4096,groups=8,values_per_group=16,centralized_intergroup_scalars=112,hierarchical_intergroup_scalars=7,additions_each=127,root_fan_in_before=128,root_fan_in_after=8,assume_root_in_group_zero=True)

def d01():
    rng=np.random.default_rng(0); X=rng.normal(size=(4096,4)); w=np.array([.5,.125,.03125,.0078125]); V,T=X[:1024],X[1024:]; opts=range(2,9); cov=V.T@V/len(V)
    def quant(bs):
        step=2.**(1-np.array(bs)); return np.round(w/step)*step
    def mse(bs):
        d=quant(bs)-w; return float(d@cov@d)
    valid=[(sum(b),mse(b),b) for b in it.product(opts,repeat=4) if mse(b)<=1e-5]; best=min(valid); unif=min((4*b,mse([b]*4),[b]*4) for b in opts if mse([b]*4)<=1e-5); err=lambda b:float(np.mean((T@(quant(b)-w))**2))
    return mk('PASS' if best[0]<unif[0] and err(best[2])<=1e-5 else 'FAIL',validation_n=1024,test_n=3072,uniform_bits=unif[0],mixed_bits=best[0],selected_widths=best[2],uniform_test_mse=err(unif[2]),mixed_test_mse=err(best[2]),mse_limit=1e-5,range='signed fixed point [-1,1), width includes sign',metadata_bits_excluded=True)

def d02():
    D=load_digits(); X=D.data.astype(np.int64); y=D.target%2; rows=[]
    for seed in range(10):
        tr,te=train_test_split(np.arange(len(y)),test_size=.3,stratify=y,random_state=seed); m=LogisticRegression(max_iter=300).fit(X[tr]/16,y[tr]); f=m.predict(X[te]/16); wi=np.rint(m.coef_[0]*256).astype(np.int64); bi=int(np.rint(m.intercept_[0]*256)); assert max(np.max(np.abs(wi)),abs(bi))<32768; score=X[te]@wi+16*bi; p=(score>0).astype(int); rows.append((float(np.mean(p==f)),float(np.mean(p==y[te])-np.mean(f==y[te])),int(np.max(np.abs(score)))))
    return mk('PASS' if med([r[0] for r in rows])>=.99 and med([r[1] for r in rows])>=-.01 else 'FAIL',weight_format='signed int16 with 8 fractional bits',activation_format='raw integer pixels 0..16, interpreted /16',accumulator='int64',test_n=540,agreement=stats([r[0] for r in rows]),accuracy_delta=stats([r[1] for r in rows]),max_abs_accumulator=max(r[2] for r in rows),trials=rows)

def d04():
    rng=np.random.default_rng(0); X=rng.integers(0,256,(4096,16),dtype=np.int64); W=rng.integers(-127,128,(4,4),dtype=np.int64); B=bits(4); tables=np.array([B@w for w in W]); z=X.reshape(-1,4,4); y=np.zeros(len(X),np.int64)
    for bit in range(8):
        idx=((z>>bit)&1)@np.array([8,4,2,1]); y+=(tables[np.arange(4),idx].sum(1)<<bit)
    assert exact(y,X@W.ravel()); return mk('PASS',samples=4096,features=16,baseline_multiplications_per_dot=16,distributed_arithmetic_multiplications_per_dot=0,table_lookups_per_dot=32,table_entries=64,precomputation_excluded=True,accumulator='int64',speed_tested=False)

def d05():
    S=1<<24; angles=np.linspace(-np.pi/2,np.pi/2,10001); n=16; gain=np.prod(1/np.sqrt(1+2.**(-2*np.arange(n)))); x=np.full(len(angles),round(gain*S),dtype=np.int64); y=np.zeros_like(x); z=np.rint(angles*S).astype(np.int64)
    for i in range(n):
        d=np.where(z>=0,1,-1); x,y,z=x-d*(y>>i),y+d*(x>>i),z-d*round(np.arctan(2.**(-i))*S)
    ec=float(np.max(np.abs(x/S-np.cos(angles)))); es=float(np.max(np.abs(y/S-np.sin(angles)))); return mk('PASS' if max(ec,es)<=1e-4 else 'FAIL',samples=len(angles),iterations=n,fixed_point_fractional_bits=24,max_cos_error=ec,max_sin_error=es,angle_range_radians=[float(-np.pi/2),float(np.pi/2)],lookup_constants_precomputed=True)

def e01():
    rng=np.random.default_rng(0); en=rng.random(4096)<.1; data=rng.integers(0,2,(4096,16)); a=np.zeros(16,int); b=a.copy()
    for e,d in zip(en,data):
        a=np.where(e,d,a)
        if e:b=d.copy()
        assert exact(a,b)
    return mk('PASS',cycles=len(en),registers=16,always_clocked_register_events=len(en)*16,gated_register_events=int(en.sum())*16,event_reduction=float(1-en.mean()),power_measured=False)

def e03():
    X=np.arange(100); service=[2,3,1]; fs=[lambda x:x+1,lambda x:x*x,lambda x:x-3]; a=np.array([fs[2](fs[1](fs[0](x))) for x in X]); finish=np.zeros((len(X),3),int); y=[]
    for i,x in enumerate(X):
        for j,(s,f) in enumerate(zip(service,fs)):
            finish[i,j]=max(finish[i-1,j] if i else 0,finish[i,j-1] if j else 0)+s; x=f(x)
        y.append(x)
    assert exact(a,np.array(y)); return mk('PASS',samples=len(X),assumed_stage_cycles=service,serial_cycles=len(X)*sum(service),pipelined_cycles=int(finish[-1,-1]),initiation_interval_cycles=max(service),simulated_schedule=True)

def e04():
    x=np.random.default_rng(0).integers(0,2,(4096,2)); ra=rb=rout=0; a=[]; b=[]
    for u,v in x:
        a.append(ra&rb); b.append(rout); ra,rb=u,v; rout=u&v
    assert exact(np.array(a),np.array(b)); return mk('PASS',cycles=len(x),registers_before=2,registers_after=1,initial_states_compatible=True,physical_timing_tested=False)

def e05():
    rng=np.random.default_rng(0); X=rng.integers(-128,128,(4096,4)); W=rng.integers(-128,128,4); direct=X*W; folded=np.empty_like(direct)
    for i in range(4):folded[:,i]=X[:,i]*W[i]
    assert exact(direct,folded); return mk('PASS',vectors=len(X),parallel_multipliers=4,folded_multipliers=1,parallel_assumed_cycles_per_vector=1,folded_assumed_cycles_per_vector=4,register_mux_overhead_excluded=True)

def e06():
    rng=np.random.default_rng(0); X=rng.integers(-128,128,8192); w=rng.integers(-8,8,5); ref=np.convolve(X,w[::-1],mode='valid'); q=deque(maxlen=5); out=[]
    for x in X:
        q.append(int(x))
        if len(q)==5:out.append(sum(a*int(b) for a,b in zip(q,w)))
    assert exact(ref,np.array(out)); return mk('PASS',input_scalars=len(X),kernel_size=5,output_scalars=len(out),materialized_batch_input_scalars=len(X),streaming_input_buffer_scalars=5,output_and_weights_excluded=True,physical_memory_measured=False)

def f01():
    # SAT-encode topology selection and truth table of NAND-only XOR. Tied operands allowed.
    X=bits(2); results=[]; circuit=None
    for n in range(1,5):
        clauses=[]; selectors=[]; V=[[sp.true if x else sp.false for x in X[:,i]] for i in range(2)]
        for i in range(n):
            pairs=list(it.combinations_with_replacement(range(i+2),2)); sel=[sp.Symbol(f's{i}_{j}') for j in range(len(pairs))]; selectors.append((sel,pairs)); clauses.append(sp.Or(*sel)); clauses.extend(sp.Or(~a,~b) for a,b in it.combinations(sel,2)); v=list(sp.symbols(f'v{i}_0:4'))
            for s,(a,b) in zip(sel,pairs):
                for r in range(4):clauses.append(sp.Implies(s,sp.Equivalent(v[r],~(V[a][r]&V[b][r]))))
            V.append(v)
        clauses.extend(v if x else ~v for v,x in zip(V[-1],X[:,0]^X[:,1])); sol=satisfiable(sp.And(*clauses),algorithm='dpll2'); results.append(bool(sol))
        if sol:
            circuit=[pairs[next(j for j,s in enumerate(sel) if sol.get(s,False))] for sel,pairs in selectors]; vs=list(X.T)
            for a,b in circuit:vs.append(1-(vs[a]&vs[b]))
            assert exact(vs[-1],X[:,0]^X[:,1]); break
    return mk('PASS' if results==[False,False,False,True] else 'FAIL',sat_by_gate_count=results,minimum_nand_gates=len(results),circuit=circuit,all_four_truth_rows_verified=True,solver='SymPy dpll2')

def f02():
    # Exact cut enumeration for a fixed tree; minimize LUT count, then verify mapping.
    T=('xor',('and',('or',0,1),('xor',2,3)),('or',('and',4,5),('xor',6,7))); X=bits(8)
    from functools import lru_cache
    def leaf(t):return isinstance(t,int)
    def ev(t,vals):return vals[t] if t in vals else op(t[0],ev(t[1],vals),ev(t[2],vals))
    @lru_cache(None)
    def cuts(t,k):
        out={(t,)}
        if not leaf(t):
            for a,b in it.product(cuts(t[1],k),cuts(t[2],k)):
                if len(a+b)<=k:out.add(a+b)
        return out
    @lru_cache(None)
    def best(t,k):
        if leaf(t):return 0,()
        opts=[(1+sum(best(c,k)[0] for c in cut),cut) for cut in cuts(t,k) if cut!=(t,)]
        return min(opts,key=lambda a:(a[0],repr(a[1])))
    def mapped(t,k):
        if leaf(t):return X[:,t]
        cut=best(t,k)[1]; B=bits(len(cut)); table=ev(t,dict(zip(cut,B.T))); idx=np.stack([mapped(c,k) for c in cut],axis=1)@2**np.arange(len(cut)-1,-1,-1); return table[idx]
    ref=ev(T,dict(enumerate(X.T))); a=best(T,2)[0]; b=best(T,3)[0]; assert exact(mapped(T,2),ref) and exact(mapped(T,3),ref)
    return mk('PASS' if b<a else 'FAIL',inputs=len(X),two_input_luts=a,three_input_luts=b,tree_only_mapping=True,exact_truth_table=True)

def f03():
    a,b,c=sp.symbols('a b c'); original=(a&b)|(a&c); equivalent=a&(b|c); mutant=a&(b&c); eq=satisfiable(sp.Xor(original,equivalent),algorithm='dpll2'); neq=satisfiable(sp.Xor(original,mutant),algorithm='dpll2'); assert eq is False and neq is not False
    return mk('PASS',equivalence_miter_satisfiable=False,mutant_miter_satisfiable=True,counterexample={str(k):bool(v) for k,v in neq.items()},solver='SymPy dpll2')

def f04():
    D=load_digits(); X=D.data; y=D.target%2; tr,rest=train_test_split(np.arange(len(y)),test_size=.4,random_state=0,stratify=y); val,te=train_test_split(rest,test_size=.5,random_state=100,stratify=y[rest]); models=[]; rows=[]
    for d in range(1,11):
        m=DecisionTreeClassifier(max_depth=d,random_state=0).fit(X[tr],y[tr]); models.append(m); rows.append(dict(depth=d,nodes=m.tree_.node_count,validation_error=float(np.mean(m.predict(X[val])!=y[val]))))
    front=[r for r in rows if not any(s['nodes']<=r['nodes'] and s['validation_error']<=r['validation_error'] and (s['nodes']<r['nodes'] or s['validation_error']<r['validation_error']) for s in rows)]; best=min(front,key=lambda r:r['validation_error']); eligible=[r for r in front if r['validation_error']<=best['validation_error']+.02]; chosen=min(eligible,key=lambda r:r['nodes']); testacc=lambda r:float(np.mean(models[r['depth']-1].predict(X[te])==y[te]));
    return mk('PASS' if len(front)>=2 else 'FAIL',models=len(rows),pareto_points=len(front),front=front,selected=chosen,selected_test_accuracy=testacc(chosen),best_validation_model=best,best_validation_model_test_accuracy=testacc(best),train_n=len(tr),validation_n=len(val),test_n=len(te),trials=rows)

TESTS=[('A01',a01),('A03',a03),('A04',a04),('A05',a05),('A08',a08),('B02',b02),('B05',b05),('B06',b06),('B08',b08),('C01',c01),('C02',c02),('C03',c03),('C04',c04),('D01',d01),('D02',d02),('D04',d04),('D05',d05),('E01',e01),('E03',e03),('E04',e04),('E05',e05),('E06',e06),('F01',f01),('F02',f02),('F03',f03),('F04',f04)]
if __name__=='__main__':
    results={}
    for name,fn in TESTS:
        t=time.perf_counter()
        try:r=fn()
        except Exception as e:
            import traceback; traceback.print_exc(); r=mk('ERROR',error=repr(e))
        r['wall_seconds']=round(time.perf_counter()-t,4); results[name]=r; print(name,json.dumps({k:v for k,v in r.items() if k!='trials'},ensure_ascii=False),flush=True); (ROOT/'results_remaining.json').write_text(json.dumps(results,ensure_ascii=False,indent=2))
    assert all(r['status']!='ERROR' for r in results.values())
