"""Exact possible-label union over every consistent shape, for noise-free observations."""
from run import *

def table_possible(A,slots,tr,y):
 offsets=np.arange(len(A))[:,None]*slots;codes=(A[:,tr]+offsets).ravel()
 c0=np.bincount(codes,weights=np.tile(1-y,len(A)),minlength=len(A)*slots).reshape(-1,slots)>0
 c1=np.bincount(codes,weights=np.tile(y,len(A)),minlength=len(A)*slots).reshape(-1,slots)>0
 valid=~np.any(c0&c1,axis=1)
 if not valid.any():return np.zeros(256,np.uint8),0
 ix=np.arange(valid.sum())[:,None];cells=A[valid]
 # 1 bit = label 0 possible, 2 bit = label 1 possible.
 poss=((~c1[valid][ix,cells]).astype(np.uint8)+2*(~c0[valid][ix,cells]).astype(np.uint8))
 return np.bitwise_or.reduce(poss,axis=0),int(valid.sum())

def and_possible(mat):
 # Mat +1 positive, -1 negative, 0 unknown.
 rp=(mat==1).any(1);cp=(mat==1).any(0);neg=mat==-1
 if np.any(neg & rp[:,None]&cp[None,:]):return None
 possible0=~(rp[:,None]&cp[None,:])
 possible1=~(neg | (neg&cp[None,:]).any(1)[:,None] | (neg&rp[:,None]).any(0)[None,:])
 return possible0.astype(np.uint8)+2*possible1.astype(np.uint8)

def xor_possible(mat):
 # +1 label 1, -1 label 0. BFS on all 32 vertices, including isolated vertices.
 edges=[[] for _ in range(32)]
 for i,j in zip(*np.nonzero(mat)):
  t=int(mat[i,j]==1);edges[i].append((16+j,t));edges[16+j].append((i,t))
 comp=np.full(32,-1,dtype=np.int64);val=np.zeros(32,dtype=np.uint8)
 for start in range(32):
  if comp[start]>=0:continue
  comp[start]=start;stack=[start]
  while stack:
   u=stack.pop()
   for v,t in edges[u]:
    w=int(val[u])^t
    if comp[v]<0:comp[v]=start;val[v]=w;stack.append(v)
    elif val[v]!=w:return None
 same=comp[:16,None]==comp[None,16:];pred=val[:16,None]^val[None,16:]
 return np.where(same,1+pred,3).astype(np.uint8)

def cert(tr,y):
 poss=np.zeros(256,dtype=np.uint8);counts={f:0 for f in FAMS}
 if np.all(y==y[0]):poss[:]=1+int(y[0]);counts['constant']=1
 for f,A,slots in [('unary',UA,16),('mux',MA,24)]:
  pp,num=table_possible(A,slots,tr,y);poss|=pp;counts[f]=num
 for a,b in AB:
  mat=np.zeros((16,16),np.int8);mat[a[tr],b[tr]]=2*y-1
  for f,pp in [('and',and_possible(mat)),('or',and_possible(-mat)),('xor',xor_possible(mat))]:
   if pp is None:continue
   if f=='or':pp=((pp&1)<<1)|((pp&2)>>1)
   poss|=pp[a,b];counts[f]+=1
 assert (not poss.any()) or np.all(poss>0)
 if poss.any():assert np.array_equal(poss[tr],1+y)
 return poss,counts

def verify():
 # Exhaustively verify possible output sets on a small 3x3 observation matrix.
 rng=np.random.default_rng(8877);L=((np.arange(8)[:,None]>>np.arange(3))&1).astype(np.uint8)
 preds_and=(L[:,None,:,None]&L[None,:,None,:]).reshape(-1,3,3)
 preds_xor=(L[:,None,:,None]^L[None,:,None,:]).reshape(-1,3,3)
 total=0
 for _ in range(200):
  mat=rng.choice([-1,0,1],size=(3,3));known=mat!=0
  big=np.zeros((16,16),np.int8);big[:3,:3]=mat
  for pred,pp in [(preds_and,and_possible(big)),(preds_xor,xor_possible(big))]:
   keep=np.all(pred[:,known]==(mat[known]==1),axis=1)
   if not keep.any():assert pp is None
   else:
    ref=np.any(pred[keep]==0,axis=0).astype(np.uint8)+2*np.any(pred[keep]==1,axis=0).astype(np.uint8)
    assert np.array_equal(ref,pp[:3,:3])
   total+=1
 # Check full candidate union consistency against exact training losses for different targets.
 for seed in range(4):
  targets,order,noise,*_=target_gen(seed)
  for name in targets:
   tr=order[:64];y=targets[name][tr];p,c=cert(tr,y);fit=fit_all(tr,y)
   assert all((c[f]>0)==(fit[f][0]==0) for f in FAMS)
   # For each exact fit every output must be within the certified possible set.
   for f in FAMS:
    if fit[f][0]==0:assert np.all(p & (1<<fit[f][1]))
   total+=1
 return total

def run_cert():
 t0=time.perf_counter();checks=verify();rows=[]
 for seed in range(NSEED):
  targets,order,noise,*_=target_gen(seed)
  for family,y in targets.items():
   for n in BUDGETS:
    tr,te=order[:n],order[n:];p,counts=cert(tr,y[tr]);compatible=bool(p.any());unique=compatible and bool(np.all(p!=3));fixed=(p[te]==1)|(p[te]==2)
    wrong=int(np.sum(fixed & (p[te]!=(1+y[te]))))
    if family not in ['cross','random']:assert compatible and wrong==0
    rows.append({'seed':seed,'family':family,'n_train':n,'compatible':compatible,'unique_function':unique,'fixed_fraction':float(fixed.mean()),'fixed_wrong':wrong,'fixed_count':int(fixed.sum()),'consistent_shapes':sum(counts.values()),'class_counts':counts})
  if (seed+1)%8==0:print(f'cert {seed+1}/{NSEED}',flush=True)
 summary=[]
 for family in targets:
  for n in BUDGETS:
   rs=[r for r in rows if r['family']==family and r['n_train']==n];summary.append({'family':family,'n_train':n,'compatible':sum(r['compatible'] for r in rs),'unique':sum(r['unique_function'] for r in rs),'median_fixed_fraction':float(np.median([r['fixed_fraction'] for r in rs])),'fixed_wrong':sum(r['fixed_wrong'] for r in rs),'fixed_count':sum(r['fixed_count'] for r in rs),'median_consistent_shapes':float(np.median([r['consistent_shapes'] for r in rs]))})
 out={'checks':checks,'wall_seconds':time.perf_counter()-t0,'n_trials':len(rows),'summary':summary,'raw':rows};(ROOT/'certificate.json').write_text(json.dumps(out,indent=2));print('checks',checks,'wall',out['wall_seconds'],'trials',len(rows),flush=True)
 for s in summary:print(s,flush=True)
if __name__=='__main__':run_cert()
