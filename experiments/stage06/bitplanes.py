import os
for v in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ[v]='1'
import sys,time,json
from pathlib import Path
import numpy as np,pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import Ridge,LogisticRegression
from sklearn.datasets import load_diabetes
from threadpoolctl import threadpool_limits
from fixed import split
P=Path(__file__).resolve().parent
sys.path.insert(0,str(P/'decoder'))
from projection import fit_projection,ROWS,FS,predict,solve

def prob(ztr,yt,z):
    if np.unique(yt).size==1:return np.full(len(z),yt[0],float)
    return LogisticRegression(C=1,max_iter=500).fit(ztr,yt).predict_proba(z)[:,1]

def synthetic():
    r=[];t=time.perf_counter();I=np.arange(256);X=np.column_stack([I%16,I//16])/15.;Z=PolynomialFeatures(2,include_bias=False).fit_transform(X);B=6;weights=2**np.arange(B)
    for seed in range(12):
        rng=np.random.default_rng(66000+seed);order=rng.permutation(256);test=order[192:];u=rng.random((192,B));normal=rng.normal(size=192)
        codes=[]
        for bit in range(B):
            c=int(rng.integers(1<<9))|sum(1<<int(i) for i in rng.choice(np.arange(9,37),3,replace=False));codes.append(predict(ROWS,c))
        logic=np.array(codes).T@weights
        smooth=np.rint(63*(.15+.35*X[:,0]+.25*X[:,1]**2+.2*X[:,0]*X[:,1])).astype(int)
        for fam,truth in [('logic',logic),('smooth',smooth)]:
            for n in (128,192):
                tr=order[:n];assert not np.intersect1d(tr,test).size
                for noise in ('none','bitflip10','additive2'):
                    obs=truth[tr].copy()
                    if noise=='bitflip10':obs^=(u[:n]<.1).astype(int)@weights
                    elif noise=='additive2':obs=np.clip(np.rint(obs+2*normal[:n]),0,63).astype(int)
                    bits=((obs[:,None]>>np.arange(B))&1).astype(np.uint8);out=[];strict=[];qok=0
                    for j in range(B):
                        c,rank=solve(ROWS[tr],bits[:,j],len(FS));qok+=int(c is not None);strict.append(None if c is None else predict(ROWS,c))
                        p=fit_projection(tr,bits[:,j]);out.append(predict(ROWS,p))
                    soft=np.column_stack([prob(Z[tr],bits[:,j],Z) for j in range(B)])
                    preds={'rm_projection':np.array(out).T@weights,'bit_logistic_soft':soft@weights,'bit_logistic_hard':(soft>=.5)@weights,'ridge_poly':np.clip(Ridge(alpha=.01).fit(Z[tr],obs).predict(Z),0,63),'forest':RandomForestRegressor(n_estimators=48,n_jobs=1,random_state=seed).fit(X[tr],obs).predict(X)}
                    for meth,p in preds.items():
                        pr=np.clip(np.rint(p),0,63).astype(int);a=np.mean((p[test]-truth[test])**2)**.5
                        r.append(dict(seed=seed,family=fam,n=n,noise=noise,method=meth,rmse=float(a),mae=float(np.mean(np.abs(p[test]-truth[test]))),exact_code=float(np.mean(pr[test]==truth[test])),full_exact=int(np.array_equal(pr,truth)),bit_accuracy=float(np.mean(((pr[test,None]>>np.arange(B))&1)==((truth[test,None]>>np.arange(B))&1))),strict_consistent_planes=qok,train_corruption=float(np.mean(obs!=truth[tr]))))
        print('synthetic',seed,round(time.perf_counter()-t,3),flush=True)
    pd.DataFrame(r).to_csv(P/'synthetic_raw.csv',index=False)
    return dict(rows=len(r),conditions=len(r)//5,seconds=time.perf_counter()-t)

def real():
    r=[];t=time.perf_counter();ds=load_diabetes();y=ds.target;B=6;weights=2**np.arange(B)
    for seed in range(12):
        z,tr,va,te=split(ds.data,y,46000+seed,False);lo=y[tr].min();step=(y[tr].max()-lo)/63;codes=np.clip(np.rint((y[tr]-lo)/step),0,63).astype(int);bits=((codes[:,None]>>np.arange(B))&1)
        ps=np.column_stack([prob(z[tr],bits[:,j],z[te]) for j in range(B)]);ordp=np.column_stack([prob(z[tr],(codes>=j).astype(int),z[te]) for j in range(1,64)])
        preds={'bit_logistic_soft':lo+step*(ps@weights),'bit_logistic_hard':lo+step*((ps>=.5)@weights),'ordinal_soft':lo+step*ordp.sum(1),'ridge':Ridge(alpha=1).fit(z[tr],y[tr]).predict(z[te]),'forest':RandomForestRegressor(n_estimators=64,n_jobs=1,random_state=seed).fit(z[tr],y[tr]).predict(z[te]),'mean':np.repeat(y[tr].mean(),len(te))}
        for meth,p in preds.items():r.append(dict(seed=seed,method=meth,rmse=float(np.sqrt(np.mean((p-y[te])**2))),mae=float(np.mean(np.abs(p-y[te]))),n_test=len(te),step=step))
    pd.DataFrame(r).to_csv(P/'real_output_raw.csv',index=False);return dict(rows=len(r),seconds=time.perf_counter()-t)
if __name__=='__main__':
    with threadpool_limits(limits=1):
        m=dict(synthetic=synthetic(),real=real());(P/'bitplanes_meta.json').write_text(json.dumps(m,indent=2));print(m,flush=True)
