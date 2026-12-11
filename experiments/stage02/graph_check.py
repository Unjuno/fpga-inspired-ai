from run import *
from collections import deque

def graph(k,idx,y):
 a,b=ADDR[k][:,idx];adj=[[] for _ in range(32)]
 for i,j,v in zip(a,b,y):
  i=int(i);j=int(j)+16;v=int(v);adj[i].append((j,v));adj[j].append((i,v))
 value=[-1]*32;components=0
 for root in range(32):
  if value[root]>=0:continue
  components+=1;value[root]=0;todo=[root]
  while todo:
   i=todo.pop()
   for j,v in adj[i]:
    w=value[i]^v
    if value[j]<0:value[j]=w;todo.append(j)
    elif value[j]!=w:return None
 aa,bb=ADDR[k];v=np.array(value,dtype=np.uint8)
 return components,v[aa]^v[16+bb]

def check():
 rows=[];t=time.perf_counter()
 for seed in range(NSEED):
  rng=np.random.default_rng(10000+seed);true=int(rng.integers(35));a,b=ADDR[true];t1=rng.permutation(np.repeat([0,1],8)).astype(np.uint8);t2=rng.permutation(np.repeat([0,1],8)).astype(np.uint8);target_xor=t1[a]^t2[b];p,q=PARTS[true]
  cross=target_xor^(X[:,p[0]]&X[:,q[0]]);rand=rng.permutation(np.repeat([0,1],128)).astype(np.uint8);order=rng.permutation(256)
  for family,target in [('xor_clean',target_xor),('cross_interaction',cross),('random_balanced',rand)]:
   for n in BUDGETS:
    idx=order[:n];y=target[idx];good=[]
    for k in range(35):
     g=graph(k,idx,y);e=fit(k,idx,y);assert (g is not None)==(e[0]==0)
     if g is not None:
      c,pred=g;assert np.array_equal(pred[idx],y);good.append((k,c,pred))
    certificate=bool(good) and all(c==1 and np.array_equal(pred,good[0][2]) for k,c,pred in good)
    exact=bool(good) and np.array_equal(good[0][2],target)
    if certificate and family=='xor_clean':assert exact
    rows.append({'seed':seed,'family':family,'n_train':n,'consistent_splits':len(good),'selected_components':good[0][1] if good else None,'certificate':certificate,'exact':exact,'true_components':next((c for k,c,pred in good if k==true),None)})
 print('time',time.perf_counter()-t,'cross_checks',len(rows)*35)
 for f in ['xor_clean','cross_interaction','random_balanced']:
  for n in BUDGETS:
   r=[x for x in rows if x['family']==f and x['n_train']==n];print(f,n,'consistent',sum(x['consistent_splits']>0 for x in r),'certified',sum(x['certificate'] for x in r),'exact',sum(x['exact'] for x in r),'true connected',sum(x['true_components']==1 for x in r))
 (ROOT/'graph_checks.json').write_text(json.dumps(rows,indent=2))
if __name__=='__main__':check()
