import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[v]='1'
import numpy as np,pandas as pd,time,json,sys
from pathlib import Path
from sklearn.datasets import load_digits,load_diabetes
from sklearn.linear_model import LogisticRegression,Ridge
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits,threadpool_info
P=Path(__file__).resolve().parent

def split(x,y,seed,cls):
    tr,te=train_test_split(np.arange(len(y)),test_size=.25,random_state=seed,stratify=y if cls else None);tr,va=train_test_split(tr,test_size=1/3,random_state=seed+100,stratify=y[tr] if cls else None)
    assert len(set(tr)&set(va))==len(set(tr)&set(te))==len(set(va)&set(te))==0
    lo=x[tr].min(0);span=x[tr].max(0)-lo;span[span==0]=1
    return np.clip((x-lo)/span,0,1),tr,va,te

def quant(z,w,b,xb,wb):
    sx=1/((1<<xb)-1);sw=max(np.abs(w).max(),1e-12)/((1<<(wb-1))-1);s=sx*sw
    q=np.rint(z/sx).astype(np.int64);v=np.rint(w/sw).astype(np.int64);bias=np.rint(b/s).astype(np.int64)
    assert (np.abs(v).sum(1)*((1<<xb)-1)+np.abs(bias)).max()<2**62
    return q,v,bias,s

def bitserial(q,w,bias,xb,cls,tol=0):
    n=len(q);s=np.broadcast_to(bias,(n,len(w))).copy();active=np.ones(n,bool);out=np.zeros_like(s);used=np.full(n,xb);lo=np.minimum(w,0).sum(1);hi=np.maximum(w,0).sum(1);dlo=np.minimum(w[:,None,:]-w[None,:,:],0).sum(2);lower=np.zeros_like(s);upper=np.zeros_like(s)
    for k in reversed(range(xb)):
        ix=np.flatnonzero(active)
        if not len(ix):break
        s[ix]+=(((q[ix]>>k)&1)@w.T)<<k
        R=(1<<k)-1;lower[ix]=s[ix]+R*lo;upper[ix]=s[ix]+R*hi
        if cls:
            c=s[ix].argmax(1);lb=s[ix,c][:,None]-s[ix]+R*dlo[c];lb[np.arange(len(ix)),c]=np.iinfo(np.int64).max
            ok=(lb.min(1)>0) if k else np.ones(len(ix),bool);out[ix[ok]]=s[ix[ok]]
        else:
            mid=(lower[ix]+upper[ix])//2;ok=(np.maximum(mid-lower[ix],upper[ix]-mid).max(1)<=tol) if k else np.ones(len(ix),bool);out[ix[ok]]=mid[ok]
        used[ix[ok]]=xb-k;active[ix[ok]]=False
    full=q@w.T+bias
    assert np.all((lower<=full)&(full<=upper)) and not active.any()
    if cls:assert np.array_equal(out.argmax(1),full.argmax(1))
    else:assert np.max(np.abs(out-full))<=tol
    return out,used

def da(q,w,bias,xb,g):
    n,d=q.shape;c=len(w);out=np.broadcast_to(bias,(n,c)).copy();bits=entries=0
    for start in range(0,d,g):
        wg=w[:,start:start+g];t=wg.shape[1];code=np.arange(1<<t,dtype=np.int64);mask=1<<np.arange(t,dtype=np.int64);table=((code[:,None]&mask)!=0).astype(np.int64)@wg.T
        for j in range(c):
            low=int(table[:,j].min());high=int(table[:,j].max());width=max(1,(-low-1).bit_length()+1 if low<0 else 1,high.bit_length()+1);bits+=len(table)*width
        entries+=table.size
        for k in range(xb):
            addr=((q[:,start:start+g]>>k)&1)@mask;out+=table[addr]<<k
    assert np.array_equal(out,q@w.T+bias)
    return bits,entries,((d+g-1)//g)*xb*c

def run():
    st=time.perf_counter();records=[];early=[];tables=[];checks=0
    for name,ds,cls in [('digits',load_digits(),True),('diabetes',load_diabetes(),False)]:
        for seed in range(12):
            z,tr,va,te=split(ds.data,ds.target,46000+seed,cls);y=ds.target;model=LogisticRegression(max_iter=1000,C=10) if cls else Ridge(alpha=1.);model.fit(z[tr],y[tr]);w=np.atleast_2d(model.coef_);b=np.atleast_1d(model.intercept_);fp=z@w.T+b
            def metric(p,ix):return float(np.mean(p[ix].argmax(1)==y[ix])) if cls else float(np.sqrt(np.mean((p[ix,0]-y[ix])**2)))
            base_v=metric(fp,va);base_t=metric(fp,te);options=[];qr={}
            for xb in (4,6,8):
                for wb in (4,6,8):
                    q,v,bias,s=quant(z,w,b,xb,wb);p=(q@v.T+bias)*s;val=metric(p,va);test=metric(p,te);ok=val>=base_v-.01 if cls else val<=base_v*1.02
                    records.append(dict(dataset=name,seed=seed,xb=xb,wb=wb,n_train=len(tr),n_val=len(va),n_test=len(te),baseline_val=base_v,baseline_test=base_t,val=val,test=test,acceptable=int(ok),payload=v.size*wb,mean_abs_score_error=float(np.mean(np.abs(p[te]-fp[te])))))
                    qr[xb,wb]=(q,v,bias,s);options.append((not ok,xb*wb,xb+wb,xb,wb))
            _,_,_,sx,sw=min(options) if any(not a[0] for a in options) else (True,64,16,8,8)
            for mode,xb,wb in [('8bit',8,8),('selected',sx,sw)]:
                q,v,bias,s=qr[xb,wb];qt=q[te];full=qt@v.T+bias;full_metric=metric((q@v.T+bias)*s,te)
                for eps in ([0] if cls else [0,.01,.02,.05,.1]):
                    tol=int(np.floor(eps*np.std(y[tr])/s));t=time.perf_counter();pred,used=bitserial(qt,v,bias,xb,cls,tol);elapsed=time.perf_counter()-t;checks+=len(te);actual=float(np.mean(pred.argmax(1)==y[te])) if cls else float(np.sqrt(np.mean((pred[:,0]*s-y[te])**2)))
                    early.append(dict(dataset=name,seed=seed,mode=mode,xb=xb,wb=wb,tolerance_sd=eps,tolerance_absolute=tol*s,full_metric=full_metric,metric=actual,baseline_test=base_t,mean_planes=float(used.mean()),plane_reduction=1-float(used.mean())/xb,max_score_error=float(np.max(np.abs(pred-full))*s) if not cls else None,agreement=float(np.mean(pred.argmax(1)==full.argmax(1))) if cls else None,n=len(te),seconds=elapsed))
                for g in (2,4,8):
                    tb,entries,reads=da(qt,v,bias,xb,g);checks+=len(te);tables.append(dict(dataset=name,seed=seed,mode=mode,xb=xb,wb=wb,group=g,table_bits=tb,table_entries=entries,weight_bits=v.size*wb,reads_per_sample=reads,macs_per_sample=v.size))
        print(name,'done',round(time.perf_counter()-st,3),flush=True)
    for name,r in [('fixed_raw',records),('early_raw',early),('da_raw',tables)]:pd.DataFrame(r).to_csv(P/(name+'.csv'),index=False)
    (P/'fixed_meta.json').write_text(json.dumps(dict(seconds=time.perf_counter()-st,checks=checks,threads=threadpool_info(),python=sys.version,numpy=np.__version__),indent=2))
if __name__=='__main__':
    with threadpool_limits(limits=1):run()
