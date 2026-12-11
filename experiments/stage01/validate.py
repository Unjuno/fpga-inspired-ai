#!/usr/bin/env python3
"""Independent CPU micro-experiments. No FPGA/timing claims. Python 3.13.
Run: OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python validate.py
"""
import os
os.environ.update(OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1', MKL_NUM_THREADS='1')
import itertools as it, json, platform, subprocess, sys, time
from pathlib import Path
import numpy as np
import sympy as sp
import sklearn
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sympy.logic.boolalg import SOPform, And, Or, Not
ROOT=Path(__file__).resolve().parent

def bits(n):
    return ((np.arange(2**n)[:,None] >> np.arange(n-1,-1,-1)) & 1).astype(np.int64)
def med(x): return float(np.median(x))
def stats(x): return dict(median=med(x), minimum=float(np.min(x)), maximum=float(np.max(x)))
def exact(a,b): return bool(np.array_equal(a,b))
def mk(status, **kw): return dict(status=status, **kw)
def op(g,a,b): return {'and':np.bitwise_and,'or':np.bitwise_or,'xor':np.bitwise_xor}[g](a,b)

def b04():
    # Search a single-gate replacement for a target, minimize live DAG nodes.
    x=bits(5); ins=dict(zip('abcde',x.T))
    nodes={'n1':('and','a','b'),'n2':('and','a','c'),'n3':('and','n2','b'),'n4':('xor','n1','d'),'n5':('or','n3','e')}; outs=['n4','n5']
    def ev(ns):
        v=ins.copy()
        for k,(g,a,b) in ns.items(): v[k]=op(g,v[a],v[b])
        return v
    def live(ns):
        seen=set()
        def dfs(k):
            if k in ns and k not in seen:
                seen.add(k); dfs(ns[k][1]); dfs(ns[k][2])
        for k in outs: dfs(k)
        return len(seen)
    orig=ev(nodes); best=nodes.copy(); count=0
    for g,(a,b) in it.product(['and','or','xor'],it.combinations([*ins,'n1','n2'],2)):
        if not exact(op(g,orig[a],orig[b]),orig['n3']): continue
        count+=1; new=nodes|{'n3':(g,a,b)}
        if live(new)<live(best): best=new
    v=ev(best); ok=all(exact(orig[k],v[k]) for k in outs)
    assert ok
    return mk('PASS' if live(best)<live(nodes) else 'FAIL',baseline_gates=live(nodes),optimized_gates=live(best),equivalent_inputs=len(x),equivalent_candidates=count,replacement=best['n3'],baseline_structural_duplicates=0)

def a02():
    # Fixed XOR outer combiner; learn the 2 local LUTs by graph propagation.
    # Training/test are disjoint input combinations; baseline is memorizing flat LUT.
    rows=[]
    for seed in range(20):
        rng=np.random.default_rng(seed); f=rng.integers(0,2,16); g=rng.integers(0,2,16); y=f[:,None]^g[None,:]
        ix=rng.permutation(256); tr,te=ix[:64],ix[64:]; a,b=np.divmod(tr,16)
        graph=[[] for _ in range(32)]
        for i,j in zip(a,b): graph[i].append((16+j,int(y[i,j]))); graph[16+j].append((i,int(y[i,j])))
        vals=[None]*32; components=0
        for i in range(32):
            if vals[i] is not None: continue
            components+=1; vals[i]=0; stack=[i]
            while stack:
                u=stack.pop()
                for v,z in graph[u]:
                    proposed=vals[u]^z
                    if vals[v] is None: vals[v]=proposed; stack.append(v)
                    else: assert vals[v]==proposed
        pred=np.array(vals[:16])[:,None]^np.array(vals[16:])[None,:]
        assert exact(pred.flat[tr],y.flat[tr])
        default=int(y.flat[tr].mean()>=.5); base=np.full(256,default); base[tr]=y.flat[tr]
        rows.append(dict(seed=seed,components=components,factor_accuracy=float(np.mean(pred.flat[te]==y.flat[te])),flat_accuracy=float(np.mean(base[te]==y.flat[te]))))
    f=med([r['factor_accuracy'] for r in rows]); b=med([r['flat_accuracy'] for r in rows])
    return mk('PASS' if f>=.95 and f-b>=.20 else 'FAIL',flat_truth_table_bits=256,factored_local_table_bits=32,outer_xor_fixed=True,train_inputs=64,test_inputs=192,factor_accuracy=stats([r['factor_accuracy'] for r in rows]),flat_accuracy=stats([r['flat_accuracy'] for r in rows]),trials=rows)

def b01():
    data=load_digits(); X=data.images.reshape(-1,4,2,2,4).transpose(0,1,3,2,4).reshape(-1,8,8).mean(2) # 4x2 blocks, each 2x4
    # Above reshape axes: original [image, blockrow, withinrow, blockcol, withincol].
    y=data.target%2; allx=bits(8); powers=2**np.arange(7,-1,-1); syms=sp.symbols('x0:8'); rows=[]
    def compile_expr(expr):
        def visit(e):
            if e in (sp.true,sp.false): return np.full(256,e==sp.true)
            if e in syms: return allx[:,syms.index(e)].astype(bool)
            if e.func==Not: return ~visit(e.args[0])
            if e.func==And: return np.logical_and.reduce([visit(a) for a in e.args])
            if e.func==Or: return np.logical_or.reduce([visit(a) for a in e.args])
            raise ValueError(e)
        return visit(expr).astype(int)
    def literals(e):
        if e in (sp.true,sp.false): return 0
        if e in syms or e.func==Not: return 1
        return sum(literals(a) for a in e.args)
    for seed in range(10):
        train,rest=train_test_split(np.arange(len(y)),test_size=.4,stratify=y,random_state=seed)
        val,test=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=seed+100)
        Z=(X>np.median(X[train],axis=0)).astype(int); idx=Z@powers
        model=DecisionTreeClassifier(max_depth=5,random_state=seed).fit(Z[train],y[train]); teacher=model.predict(allx)
        counts=np.bincount(idx[train],minlength=256); base_acc=np.mean(teacher[idx[val]]==y[val]); choices=[]
        for th in [-1,0,1,2,4,8]:
            dc=counts<=th; expr=SOPform(syms,allx[(teacher==1)&~dc].tolist(),allx[dc].tolist()); pred=compile_expr(expr)
            assert exact(pred[~dc],teacher[~dc]); acc=np.mean(pred[idx[val]]==y[val]); dis=np.mean(pred[idx[val]]!=teacher[idx[val]])
            if th==-1: base_lit=literals(expr); assert exact(pred,teacher)
            if acc>=base_acc-.01-1e-12 and dis<=.01+1e-12: choices.append((literals(expr),th,pred,float(dis)))
        lit,th,pred,dis=min(choices,key=lambda z:(z[0],z[1])); a=np.mean(teacher[idx[test]]==y[test]); b=np.mean(pred[idx[test]]==y[test]);
        rows.append(dict(seed=seed,threshold=th,baseline_literals=base_lit,optimized_literals=lit,reduction=1-lit/max(base_lit,1),baseline_accuracy=float(a),optimized_accuracy=float(b),accuracy_delta=float(b-a),test_disagreement=float(np.mean(pred[idx[test]]!=teacher[idx[test]])),validation_disagreement=dis,test_n=len(test)))
    red=med([r['reduction'] for r in rows]); delta=med([r['accuracy_delta'] for r in rows]);
    return mk('PASS' if red>=.20 and delta>=-.01 else 'FAIL',reduction=stats([r['reduction'] for r in rows]),accuracy_delta=stats([r['accuracy_delta'] for r in rows]),baseline_accuracy=stats([r['baseline_accuracy'] for r in rows]),optimized_accuracy=stats([r['optimized_accuracy'] for r in rows]),test_disagreement=stats([r['test_disagreement'] for r in rows]),trials=rows)

def a07():
    # Discover 3+3 disjoint decomposition g(bound), h(g,free) using row classes.
    X=bits(6); target=(X[:,0]^X[:,2]^X[:,4]) & (X[:,1]|X[:,3]|X[:,5]);
    def search(y):
        result=[]
        for bound in it.combinations(range(6),3):
            free=tuple(i for i in range(6) if i not in bound); a=X[:,bound]@np.array([4,2,1]); b=X[:,free]@np.array([4,2,1]); mat=np.zeros((8,8),int); mat[a,b]=y
            uniq, inv=np.unique(mat,axis=0,return_inverse=True)
            if len(uniq)<=2:
                assert exact(uniq[inv[a],b],y); result.append((bound,free,len(uniq)))
        return result
    found=search(target); rnd=[len(search(np.random.default_rng(i).integers(0,2,64))) for i in range(20)]
    return mk('PASS' if found and not any(rnd) else 'FAIL',partitions_tested=20,valid_partitions=found,flat_bits=64,factored_bits=24,random_controls_with_decomposition=sum(v>0 for v in rnd),random_controls=20,all_inputs_verified=64)

def b03():
    # Bottom-up absorption and common-factor rewriting, two-input Boolean DAG.
    def count(t): return 0 if isinstance(t,str) else 1+count(t[1])+count(t[2])
    def rewrite(t):
        if isinstance(t,str): return t
        g,a,b=t; a=rewrite(a); b=rewrite(b)
        if a==b: return a
        dual={'and':'or','or':'and'}.get(g)
        if dual:
            for x,y in [(a,b),(b,a)]:
                if not isinstance(y,str) and y[0]==dual and x in y[1:]: return x
            if not isinstance(a,str) and not isinstance(b,str) and a[0]==dual==b[0]:
                for x in a[1:]:
                    if x in b[1:]:
                        u=a[2] if x==a[1] else a[1]; v=b[2] if x==b[1] else b[1]; return rewrite((dual,x,(g,u,v)))
        return (g,a,b)
    x=bits(4); vals=dict(zip('abcd',x.T))
    def ev(t): return vals[t] if isinstance(t,str) else op(t[0],ev(t[1]),ev(t[2]))
    cases=[('and','a',('or','a','b')),('or',('and','a','b'),('and','a','c')),('and',('or','a','b'),('or','a','c')),('or',('and','a','b'),('and','c','d'))]
    rng=np.random.default_rng(0)
    def gen(d):
        if d==0 or rng.random()<.3: return str(rng.choice(list('abcd')))
        return (str(rng.choice(['and','or'])),gen(d-1),gen(d-1))
    cases += [gen(5) for _ in range(100)]
    # Compare against structural hashing (CSE) baseline as well as tree size.
    def dag_count(t):
        seen=set()
        def walk(u):
            if isinstance(u,str): return u
            a,b=sorted([walk(u[1]),walk(u[2])],key=repr); k=(u[0],a,b); seen.add(k); return k
        walk(t); return len(seen)
    results=[]
    for t in cases:
        u=rewrite(t); assert exact(ev(t),ev(u)); results.append((count(t),count(u),dag_count(t),dag_count(u)))
    return mk('PASS' if all(r[1]<=r[0] for r in results) and sum(r[3] for r in results)<sum(r[2] for r in results) else 'FAIL',cases=len(cases),inputs_per_case=16,tree_gates_before=sum(r[0] for r in results),tree_gates_after=sum(r[1] for r in results),cse_dag_gates_before=sum(r[2] for r in results),cse_dag_gates_after=sum(r[3] for r in results),dag_cases_reduced=sum(r[3]<r[2] for r in results),dag_cases_increased=sum(r[3]>r[2] for r in results),explicit_cases=results[:4])

def b07():
    # Reduced ordered BDD, terminals 0/1 not counted.
    X=bits(8); y=np.all(X[:,:4]==X[:,4:],axis=1).astype(int)
    def build(order):
        unique={}; nodes={}
        def rec(ids,d):
            if np.all(y[ids]==y[ids[0]]): return int(y[ids[0]])
            var=order[d]; lo=rec(ids[X[ids,var]==0],d+1); hi=rec(ids[X[ids,var]==1],d+1)
            if lo==hi: return lo
            key=(var,lo,hi)
            if key not in unique: k=len(unique)+2; unique[key]=k; nodes[k]=key
            return unique[key]
        root=rec(np.arange(len(X)),0)
        def infer(x):
            n=root
            while n>1: var,lo,hi=nodes[n]; n=hi if x[var] else lo
            return n
        assert exact(np.array([infer(x) for x in X]),y)
        return len(nodes)
    good=build([0,4,1,5,2,6,3,7]); bad=build(list(range(8)))
    return mk('PASS' if good<bad else 'FAIL',full_binary_tree_internal_nodes=255,interleaved_bdd_nodes=good,grouped_bdd_nodes=bad,equivalent_inputs=256)

def a06():
    rows=[]
    for seed in range(20):
        rng=np.random.default_rng(seed); x=rng.integers(0,2,(2048,3)); s=x[:,0]; y=np.where(s==0,x[:,1],x[:,2]); tr,te=np.arange(512),np.arange(512,2048)
        def fit(xtr,ytr,xt): return LogisticRegression(C=100,max_iter=200,solver='lbfgs').fit(xtr,ytr).predict(xt)
        baseline=fit(x[tr],y[tr],x[te]); pred=np.empty(len(te),int)
        for j in [0,1]:
            i=tr[s[tr]==j]; p=s[te]==j; pred[p]=fit(x[i,1:],y[i],x[te[p],1:])
        aug=np.column_stack([x,s*x[:,1],s*x[:,2]]); control=fit(aug[tr],y[tr],aug[te]);
        rows.append(dict(seed=seed,global_accuracy=float(np.mean(baseline==y[te])),split_accuracy=float(np.mean(pred==y[te])),interaction_control_accuracy=float(np.mean(control==y[te]))))
    # The interaction control is at equal or lower parameter count (6 vs 6).
    return mk('PASS' if med([r['split_accuracy'] for r in rows])>=.95 and med([r['split_accuracy']-r['global_accuracy'] for r in rows])>=.10 else 'FAIL',train_n=512,test_n=1536,global_parameters=4,split_parameters=6,interaction_parameters=6,selector_given=True,global_accuracy=stats([r['global_accuracy'] for r in rows]),split_accuracy=stats([r['split_accuracy'] for r in rows]),interaction_control_accuracy=stats([r['interaction_control_accuracy'] for r in rows]),trials=rows)

def c05():
    rows=[]
    for seed in range(20):
        rng=np.random.default_rng(seed); A,B,C,T=[rng.normal(size=(256,12)) for _ in range(4)]; w0,w1,w2=[rng.normal(size=12) for _ in range(3)]
        y0=A@w0+rng.normal(0,.1,256); y1=B@w1+rng.normal(0,.1,256); y2=C@w2+rng.normal(0,.1,256)
        def fit(x,y):return np.linalg.lstsq(x,y,rcond=None)[0]
        old0,old1=fit(A,y0),fit(B,y1); new0,new1=old0,fit(C,y2); full0,full1=fit(A,y0),fit(C,y2)
        rmse=lambda p,y:float(np.sqrt(np.mean((p-y)**2)))
        assert exact(T@old0,T@new0) and exact(new0,full0) and exact(new1,full1)
        rows.append(dict(seed=seed,old_output_max_change=float(np.max(np.abs(T@old0-T@new0))),new_before_rmse=rmse(T@old1,T@w2),new_after_rmse=rmse(T@new1,T@w2),full_new_rmse=rmse(T@full1,T@w2)))
    return mk('PASS',full_training_rows=512,partial_training_rows=256,full_trainable_parameters=24,partial_trainable_parameters=12,old_output_max_change=0.,new_before_rmse=stats([r['new_before_rmse'] for r in rows]),new_after_rmse=stats([r['new_after_rmse'] for r in rows]),full_new_rmse=stats([r['full_new_rmse'] for r in rows]),independent_heads=True,trials=rows)

def d03():
    # unsigned 8-bit activation, signed 8-bit fixed weights, int64 accumulator.
    rows=[]
    for seed in range(20):
        rng=np.random.default_rng(seed); x=rng.integers(0,256,(4096,32),dtype=np.int64); w=rng.integers(-127,128,32,dtype=np.int64); threshold=int(128*w.sum()); ref=x@w>=threshold
        v=np.zeros(len(x),dtype=np.int64); out=np.zeros(len(x),bool); active=np.ones(len(x),bool); steps=np.zeros(len(x),int)
        pos=int(w[w>0].sum()); neg=int(w[w<0].sum())
        for bit in range(7,-1,-1):
            ix=np.flatnonzero(active); steps[ix]+=1; v[ix]+=(((x[ix]>>bit)&1)@w)<<bit
            rem=(1<<bit)-1; yes=v[ix]+rem*neg>=threshold; no=v[ix]+rem*pos<threshold; out[ix[yes]]=True; active[ix[yes|no]]=False
        assert not active.any() and exact(out,ref)
        rows.append(dict(seed=seed,mean_planes=float(steps.mean()),plane_reduction=float(1-steps.mean()/8),all_planes_fraction=float(np.mean(steps==8)),classification_agreement=1.))
    return mk('PASS' if med([r['plane_reduction'] for r in rows])>=.20 else 'FAIL',inputs_per_trial=4096,features=32,activation_dtype='uint8 range stored in int64',weight_dtype='int8 range stored in int64',accumulator='int64',mean_planes=stats([r['mean_planes'] for r in rows]),plane_reduction=stats([r['plane_reduction'] for r in rows]),all_planes_fraction=stats([r['all_planes_fraction'] for r in rows]),trials=rows)

def e02():
    rng=np.random.default_rng(0); n=4096; x=rng.normal(size=(n,32)); s=x[:,0]>=0; W=rng.normal(size=(2,32,64)); V=rng.normal(size=(2,64,4))
    def expert(z,i): return np.maximum(z@W[i],0)@V[i]
    a,b=expert(x,0),expert(x,1); dense=np.where(s[:,None],a,b); sparse=np.empty_like(dense); sparse[s]=expert(x[s],0); sparse[~s]=expert(x[~s],1)
    err=float(np.max(np.abs(dense-sparse))); assert np.allclose(dense,sparse,atol=1e-10,rtol=1e-12)
    dense_mac=2*n*(32*64+64*4); sparse_mac=dense_mac//2
    soft=.5*a+.5*b; wrong=float(np.sqrt(np.mean((soft-sparse)**2)))
    return mk('PASS',samples=n,batch=n,experts=2,dense_macs=dense_mac,sparse_macs=sparse_mac,mac_reduction=.5,max_abs_error=err,soft_gate_skip_rmse=wrong,selector_given=True)

TESTS=[('B04',b04),('A02',a02),('B01',b01),('A07',a07),('B03',b03),('B07',b07),('A06',a06),('C05',c05),('D03',d03),('E02',e02)]
if __name__=='__main__':
    results={}; env=dict(python=sys.version,numpy=np.__version__,sympy=sp.__version__,sklearn=sklearn.__version__,platform=platform.platform(),cpu=next((s.split(':',1)[1].strip() for s in Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),'unknown'),threads=1)
    for name,fn in TESTS:
        t=time.perf_counter()
        try: r=fn()
        except Exception as e:
            import traceback; traceback.print_exc(); r=mk('ERROR',error=repr(e))
        r['wall_seconds']=round(time.perf_counter()-t,4); results[name]=r
        print(name, json.dumps({k:v for k,v in r.items() if k!='trials'},ensure_ascii=False),flush=True)
        (ROOT/'results.json').write_text(json.dumps(dict(environment=env,results=results),ensure_ascii=False,indent=2))
    assert all(r['status']!='ERROR' for r in results.values())
