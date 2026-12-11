import os
for key in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import ctypes as C,itertools,json,time,sys,platform,subprocess,csv
from pathlib import Path
import numpy as np, sklearn
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
ROOT=Path(__file__).resolve().parent
lib=C.CDLL(str(ROOT/'libexact.so'));lib.fit_xor.argtypes=[C.POINTER(C.c_int8),C.c_int,C.POINTER(C.c_uint16),C.POINTER(C.c_uint16)];lib.fit_xor.restype=C.c_int
X=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.uint8)
PARTS=[(p,tuple(i for i in range(8) if i not in p)) for p in itertools.combinations(range(8),4) if 0 in p]
ADDR=np.array([[X[:,p]@(1<<np.arange(4)),X[:,q]@(1<<np.arange(4))] for p,q in PARTS])
BUDGETS=[32,48,64,96,128];FAMILIES=['xor_clean','xor_noise05','xor_noise15','cross_interaction','random_balanced'];NSEED=32
BASES=['flat_lut','knn','tree','forest','fixed_split','oracle','search']
def fit(k,idx,y):
 a,b=ADDR[k][:,idx];mat=np.zeros((16,16),dtype=np.int8);mat[a,b]=1-2*y.astype(np.int8)
 l,r=C.c_uint16(),C.c_uint16();loss=lib.fit_xor(mat.ctypes.data_as(C.POINTER(C.c_int8)),len(idx),C.byref(l),C.byref(r));aa,bb=ADDR[k]
 pred=(((l.value>>aa)^(r.value>>bb))&1).astype(np.uint8);assert np.count_nonzero(pred[idx]!=y)==loss
 return loss,pred,int(l.value),int(r.value)
def brute_check():
 rng=np.random.default_rng(424242);sgn=(1-2*((np.arange(32768)[:,None]>>np.arange(15))&1)).astype(np.int16);sgn=np.column_stack([np.ones(len(sgn),dtype=np.int16),sgn])
 for _ in range(8):
  k=int(rng.integers(35));idx=rng.choice(256,size=int(rng.integers(25,150)),replace=False);y=rng.integers(0,2,len(idx),dtype=np.uint8);a,b=ADDR[k][:,idx];mat=np.zeros((16,16),dtype=np.int16);mat[a,b]=1-2*y.astype(np.int16)
  assert fit(k,idx,y)[0]==(len(idx)-np.max(np.abs(sgn@mat).sum(axis=1)))//2
 return 8
def run():
 t0=time.perf_counter();checks=brute_check();rows=[]
 for seed in range(NSEED):
  rng=np.random.default_rng(10000+seed);true=int(rng.integers(35));a,b=ADDR[true];t1=rng.permutation(np.repeat([0,1],8)).astype(np.uint8);t2=rng.permutation(np.repeat([0,1],8)).astype(np.uint8);target_xor=t1[a]^t2[b];p,q=PARTS[true]
  cross=target_xor^(X[:,p[0]]&X[:,q[0]]);rand=rng.permutation(np.repeat([0,1],128)).astype(np.uint8);order=rng.permutation(256);fixed=int(rng.integers(35));noise_u=rng.random(256)
  targets={'xor_clean':target_xor,'xor_noise05':target_xor,'xor_noise15':target_xor,'cross_interaction':cross,'random_balanced':rand}
  # Evaluation metadata only, never fed to the learner.
  valid_parts={f:[k for k in range(35) if fit(k,np.arange(256),targets[f])[0]==0] for f in ['xor_clean','cross_interaction','random_balanced']};assert true in valid_parts['xor_clean']
  for family in FAMILIES:
   target=targets[family];valid=valid_parts['xor_clean' if family.startswith('xor') else family];rate={'xor_noise05':.05,'xor_noise15':.15}.get(family,0);noisy=target^(noise_u<rate).astype(np.uint8)
   for n in BUDGETS:
    tr,te=order[:n],order[n:];y=noisy[tr];assert not np.intersect1d(tr,te).size
    start=time.perf_counter();fits=[fit(k,tr,y) for k in range(35)];losses=np.array([f[0] for f in fits]);k=int(np.argmin(losses));elapsed=time.perf_counter()-start
    preds={'search':fits[k][1],'fixed_split':fits[fixed][1],'oracle':fits[true][1]};flat=np.full(256,int(np.sum(y)*2>len(y)),dtype=np.uint8);flat[tr]=y;preds['flat_lut']=flat
    for name,model in [('knn',KNeighborsClassifier(n_neighbors=5,metric='hamming',algorithm='brute',n_jobs=1)),('tree',DecisionTreeClassifier(random_state=seed)),('forest',RandomForestClassifier(n_estimators=32,random_state=seed,n_jobs=1))]:
     model.fit(X[tr],y);preds[name]=model.predict(X)
    r={'seed':seed,'family':family,'n_train':n,'n_test':len(te),'true_split':true,'fixed_split':fixed,'selected_split':k,'n_valid_true_splits':len(valid),'selected_valid':k in valid,'selected_true':k==true,'n_best_splits':int(np.sum(losses==losses[k])),'train_errors':int(losses[k]),'full_exact':bool(np.array_equal(preds['search'],target)),'train_noise_rate':float(np.mean(y!=target[tr])),'search_seconds':elapsed,'left_mask':fits[k][2],'right_mask':fits[k][3]}
    for name in BASES:r[name]=float(np.mean(preds[name][te]==target[te]))
    rows.append(r)
  if (seed+1)%8==0:print(f'{seed+1}/{NSEED} seeds complete',flush=True)
 summary=[];brng=np.random.default_rng(9898)
 for family in FAMILIES:
  for n in BUDGETS:
   rs=[r for r in rows if r['family']==family and r['n_train']==n];s={'family':family,'n_train':n,'seeds':len(rs),'true_split_rate':float(np.mean([r['selected_true'] for r in rs])),'valid_split_rate':float(np.mean([r['selected_valid'] for r in rs])),'full_exact_rate':float(np.mean([r['full_exact'] for r in rs])),'unique_truth_rate':float(np.mean([r['n_valid_true_splits']==1 for r in rs])),'median_tied_splits':float(np.median([r['n_best_splits'] for r in rs])),'median_train_errors':float(np.median([r['train_errors'] for r in rs])),'median_search_ms':float(np.median([r['search_seconds'] for r in rs])*1000),'mean_train_noise':float(np.mean([r['train_noise_rate'] for r in rs]))}
   for b in BASES:
    v=np.array([r[b] for r in rs]);s[b]={'median':float(np.median(v)),'mean':float(np.mean(v)),'min':float(v.min()),'max':float(v.max())}
   for b in ['fixed_split','forest','oracle']:
    delta=np.array([r['search']-r[b] for r in rs]);boots=delta[brng.integers(0,len(rs),size=(5000,len(rs)))].mean(axis=1);s['delta_'+b]={'mean':float(delta.mean()),'ci95_percentile':[float(v) for v in np.quantile(boots,[.025,.975])]}
   summary.append(s)
 with (ROOT/'raw.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 meta={'python':sys.version,'numpy':np.__version__,'sklearn':sklearn.__version__,'platform':platform.platform(),'cpu':subprocess.check_output(['bash','-c',"lscpu | grep 'Model name' | head -1"],text=True).strip(),'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],'threads':1,'n_trials':len(rows),'cpp_cross_checks':checks,'wall_seconds':time.perf_counter()-t0,'partitions':PARTS,'budgets':BUDGETS,'families':FAMILIES}
 (ROOT/'results.json').write_text(json.dumps({'metadata':meta,'summary':summary},indent=2));print(json.dumps(meta,indent=2),flush=True)
 for s in summary:print(s['family'],s['n_train'],' '.join(f'{b}={100*s[b]["median"]:.1f}' for b in BASES),f'valid={s["valid_split_rate"]:.3f} exact={s["full_exact_rate"]:.3f} ties={s["median_tied_splits"]:.1f} ms={s["median_search_ms"]:.2f}',flush=True)
if __name__=='__main__':run()
