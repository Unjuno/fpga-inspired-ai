import os
for k in ['OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[k]='1'
import ctypes as C,itertools,math,json,csv,time,sys,platform,subprocess
from pathlib import Path
import numpy as np,sklearn
from sklearn.ensemble import RandomForestClassifier
ROOT=Path(__file__).resolve().parent
lib=C.CDLL(str(ROOT/'libfit.so'))
for name in ['fit_xor','fit_and']:
 f=getattr(lib,name);f.argtypes=[C.POINTER(C.c_int8),C.c_int,C.POINTER(C.c_uint16),C.POINTER(C.c_uint16)];f.restype=C.c_int
X=((np.arange(256)[:,None]>>np.arange(8))&1).astype(np.int64)
ALL=np.arange(256); PARTS=[(p,tuple(i for i in range(8) if i not in p)) for p in itertools.combinations(range(8),4) if 0 in p]
UNARY=list(itertools.combinations(range(8),4))
def addr(p):return X[:,p]@(1<<np.arange(len(p)))
AB=np.array([[addr(p),addr(q)] for p,q in PARTS]); UA=np.array([addr(p) for p in UNARY]); MUX=[]; MA=[]
for s in range(8):
 rest=tuple(i for i in range(8) if i!=s)
 for p in itertools.combinations(rest,3):
  q=tuple(i for i in rest if i not in p)
  for short_side in [0,1]:
   MUX.append((s,p,q,short_side));MA.append(np.where(X[:,s]==short_side,addr(p),8+addr(q)))
MA=np.array(MA);assert len(MUX)==560 and len(PARTS)==35 and len(UNARY)==70
BITS={'constant':4,'unary':26,'mux':37,'xor':40,'and':41,'or':41}
FAMS=list(BITS); BUDGETS=[32,48,64,96,128];NSEED=24
CONDITIONS=['xor','and','or','mux','unary','xor_noise10','and_noise10','or_noise10','mux_noise10','cross','random']
METHODS=['majority','xor_only','erm','mdl','oracle_class','forest','flat_lut']
def native(name,mat,n):
 l,r=C.c_uint16(),C.c_uint16();e=getattr(lib,name)(mat.ctypes.data_as(C.POINTER(C.c_int8)),n,C.byref(l),C.byref(r));return e,l.value,r.value

def fit_pair(kind,k,tr,y):
 a,b=AB[k];mat=np.zeros((16,16),dtype=np.int8)
 if kind=='xor':
  mat[a[tr],b[tr]]=1-2*y;err,l,r=native('fit_xor',mat,len(tr));pred=((l>>a)^(r>>b))&1
 else:
  t=y if kind=='and' else 1-y;mat[a[tr],b[tr]]=2*t-1
  err,l,r=native('fit_and',mat,int(t.sum()));pred=((l>>a)&(r>>b))&1
  if kind=='or':pred=1-pred;l^=65535;r^=65535
 assert np.count_nonzero(pred[tr]!=y)==err
 return (int(err),pred.astype(np.uint8),k,(int(l),int(r)))

def fit_tables(A,slots,tr,y):
 offsets=np.arange(len(A))[:,None]*slots; codes=(A[:,tr]+offsets).ravel()
 n0=np.bincount(codes,weights=np.tile(1-y,len(A)),minlength=len(A)*slots).reshape(-1,slots).astype(np.int64)
 n1=np.bincount(codes,weights=np.tile(y,len(A)),minlength=len(A)*slots).reshape(-1,slots).astype(np.int64)
 errors=np.minimum(n0,n1).sum(axis=1);k=int(np.argmin(errors));table=(n1[k]>n0[k]).astype(np.uint8);pred=table[A[k]]
 assert np.count_nonzero(pred[tr]!=y)==errors[k]
 return int(errors[k]),pred,k,tuple(int(v) for v in table)

def fit_all(tr,y):
 assert len(np.unique(tr))==len(tr) and np.all((y==0)|(y==1))
 maj=int(y.sum()*2>len(y));f={'constant':(int(np.count_nonzero(y!=maj)),np.full(256,maj,dtype=np.uint8),0,(maj,)),'unary':fit_tables(UA,16,tr,y),'mux':fit_tables(MA,24,tr,y)}
 for kind in ['xor','and','or']:
  best=None
  for k in range(35):
   v=fit_pair(kind,k,tr,y)
   if best is None or v[0]<best[0]:best=v
   if best[0]==0:break
  f[kind]=best
 return f

def mdl_cost(fam,e,n):
 assert 0<=e<=n//2
 return BITS[fam]+math.log2(math.comb(n,e))

def independent_checks():
 rng=np.random.default_rng(456789);checks=0
 A=((np.arange(65536)[:,None]>>np.arange(16))&1).astype(np.int16)
 for _ in range(6):
  k=int(rng.integers(35));tr=rng.choice(256,int(rng.integers(24,160)),replace=False);y=rng.integers(0,2,len(tr),dtype=np.int64);a,b=AB[k]
  for kind in ['xor','and','or']:
   mat=np.zeros((16,16),dtype=np.int16)
   if kind=='xor':
    mat[a[tr],b[tr]]=1-2*y;ref=(len(tr)-int(np.abs((1-2*A[:32768])@mat).sum(1).max()))//2
   else:
    t=y if kind=='and' else 1-y;mat[a[tr],b[tr]]=2*t-1;ref=int(t.sum()-np.maximum(A@mat,0).sum(1).max())
   assert fit_pair(kind,k,tr,y)[0]==ref;checks+=1
 for _ in range(4):
  tr=rng.choice(256,int(rng.integers(30,150)),replace=False);y=rng.integers(0,2,len(tr),dtype=np.int64)
  for A0,slots in [(UA,16),(MA,24)]:
   best=len(tr)
   for row in A0:
    counts=[[0,0] for _ in range(slots)]
    for i,v in zip(tr,y):counts[row[i]][v]+=1
    best=min(best,sum(min(c) for c in counts))
   assert fit_tables(A0,slots,tr,y)[0]==best;checks+=1
 return checks

def target_gen(seed):
 rng=np.random.default_rng(320000+seed);k=int(rng.integers(35));a,b=AB[k];p,q=PARTS[k]
 l=rng.permutation(np.repeat([0,1],8));r=rng.permutation(np.repeat([0,1],8));u=l[a];v=r[b]
 mux_idx=int(rng.integers(560));table=np.r_[rng.permutation(np.repeat([0,1],4)),rng.permutation(np.repeat([0,1],8))];mu=table[MA[mux_idx]]
 un_idx=int(rng.integers(70));un=rng.permutation(np.repeat([0,1],8))[UA[un_idx]]
 target={'xor':u^v,'and':u&v,'or':u|v,'mux':mu,'unary':un,'cross':(u^v)^(X[:,p[0]]&X[:,q[0]]),'random':rng.permutation(np.repeat([0,1],128))}
 order=rng.permutation(256);noise=rng.random(256)<.1
 return target,order,noise,k,mux_idx,un_idx

def run():
 t0=time.perf_counter();checks=independent_checks();print('Independent objective checks:',checks,flush=True);rows=[];represent=[]
 for seed in range(NSEED):
  targets,order,noise,tk,tm,tu=target_gen(seed)
  for name,t in targets.items():
   fs=fit_all(ALL,t);valid=[f for f in FAMS if fs[f][0]==0];represent.append({'seed':seed,'family':name,'representable_classes':valid,'min_errors':{f:fs[f][0] for f in FAMS}})
   if name not in ['cross','random']:assert name in valid
  for condition in CONDITIONS:
   name=condition.split('_')[0];target=targets[name];y_all=target^noise if 'noise' in condition else target
   for n in BUDGETS:
    tr,te=order[:n],order[n:];y=y_all[tr];assert not np.intersect1d(tr,te).size
    start=time.perf_counter();fits=fit_all(tr,y);elapsed=time.perf_counter()-start
    erm=min(FAMS,key=lambda f:(fits[f][0],BITS[f],f));mdl=min(FAMS,key=lambda f:(mdl_cost(f,fits[f][0],n),BITS[f],f));oracle=name if name in FAMS else None
    pred={'majority':fits['constant'][1],'xor_only':fits['xor'][1],'erm':fits[erm][1],'mdl':fits[mdl][1]}
    if oracle:pred['oracle_class']=fits[oracle][1]
    rf=RandomForestClassifier(n_estimators=32,random_state=seed,n_jobs=1);rf.fit(X[tr],y);pred['forest']=rf.predict(X)
    flat=pred['majority'].copy();flat[tr]=y;pred['flat_lut']=flat
    row={'seed':seed,'condition':condition,'n_train':n,'n_test':len(te),'erm_family':erm,'mdl_family':mdl,'erm_candidate':fits[erm][2],'mdl_candidate':fits[mdl][2],'mdl_parameters':json.dumps(fits[mdl][3]),'mdl_bits':BITS[mdl],'erm_bits':BITS[erm],'true_pair':tk,'true_mux':tm,'true_unary':tu,'noise_observed':float(np.mean(y!=target[tr])),'search_seconds':elapsed,'erm_full_exact':bool(np.array_equal(pred['erm'],target)),'mdl_full_exact':bool(np.array_equal(pred['mdl'],target))}
    for f in FAMS:row['loss_'+f]=fits[f][0];row['acc_'+f]=float(np.mean(fits[f][1][te]==target[te]))
    for method in METHODS:row[method]=float(np.mean(pred[method][te]==target[te])) if method in pred else None
    rows.append(row)
  if (seed+1)%4==0:print(f'{seed+1}/{NSEED} target seeds complete; {time.perf_counter()-t0:.2f}s',flush=True)
 summary=[];brng=np.random.default_rng(12345)
 for cond in CONDITIONS:
  for n in BUDGETS:
   rs=[r for r in rows if r['condition']==cond and r['n_train']==n];s={'condition':cond,'n_train':n,'n_seeds':len(rs)}
   for method in METHODS:
    vals=[r[method] for r in rs if r[method] is not None]
    if vals:s[method]={'median':float(np.median(vals)),'mean':float(np.mean(vals)),'min':float(np.min(vals)),'max':float(np.max(vals))}
   for method in ['erm','mdl']:
    s[method+'_family_counts']={f:sum(r[method+'_family']==f for r in rs) for f in FAMS};s[method+'_exact_count']=sum(r[method+'_full_exact'] for r in rs)
    s[method+'_bits_median']=float(np.median([r[method+'_bits'] for r in rs]))
   s['median_search_ms']=float(np.median([r['search_seconds'] for r in rs])*1000)
   for method in ['xor_only','erm','forest']:
    d=np.array([r['mdl']-r[method] for r in rs]);boot=d[brng.integers(0,len(d),(5000,len(d)))].mean(1);s['mdl_minus_'+method]={'mean':float(d.mean()),'ci95_percentile':[float(x) for x in np.quantile(boot,[.025,.975])]}
   summary.append(s)
 with (ROOT/'raw.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 (ROOT/'representability.json').write_text(json.dumps(represent,indent=2))
 meta={'python':sys.version,'numpy':np.__version__,'sklearn':sklearn.__version__,'platform':platform.platform(),'cpu':subprocess.check_output(['bash','-c',"lscpu | grep 'Model name' | head -1"],text=True).strip(),'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],'threads':1,'n_trials':len(rows),'n_seeds':NSEED,'checks':checks,'wall_seconds':time.perf_counter()-t0,'pair_candidates':PARTS,'mux_candidates':MUX,'unary_candidates':UNARY,'model_bits':BITS,'budgets':BUDGETS,'conditions':CONDITIONS}
 (ROOT/'results.json').write_text(json.dumps({'metadata':meta,'summary':summary},indent=2));print('wall_seconds',meta['wall_seconds'],flush=True)
 for s in summary:print(s['condition'],s['n_train'],' '.join(f'{m}={100*s[m]["median"]:.1f}' for m in METHODS if m in s),f'ERM_exact={s["erm_exact_count"]} MDL_exact={s["mdl_exact_count"]} bits={s["mdl_bits_median"]} ms={s["median_search_ms"]:.2f}',flush=True)
if __name__=='__main__':run()
