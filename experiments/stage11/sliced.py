import run as r,base as b,numpy as np,torch,time,json,sys
from pathlib import Path
R=Path(__file__).parent
r.lib.sliced_topk.argtypes=[r.P]*3+[r.I]*5+[r.P]*2;r.lib.sliced_topk.restype=None

def sliced(x,w,p,k):
 x=np.ascontiguousarray(x,dtype=np.int16);w=np.ascontiguousarray(w,dtype=np.int16);tail=(w[:,p:].astype(np.int64)**2).sum(1);return sliced_pre(x,w,tail,p,k)
def sliced_pre(x,w,tail,p,k):
 o=np.empty((len(x),k),np.int32);st=np.zeros((len(x),4),np.int64);r.lib.sliced_topk(x.ctypes.data,w.ctypes.data,tail.ctypes.data,len(x),x.shape[1],len(w),p,k,o.ctypes.data,st.ctypes.data);return o,st

def check():
 g=np.random.default_rng(121);n=0
 for d in [1,3,13,48]:
  x=g.integers(-127,128,(61,d),dtype=np.int16);w=g.integers(-127,128,(19,d),dtype=np.int16)
  for p in sorted(set([0,d//2,d])):
   for k in [1,5,19]:
    o,_=sliced(x,w,p,k);assert np.array_equal(o,r.order(x.astype(np.int32)@w.astype(np.int32).T,k));n+=len(x)
 return n

def main():
 start=time.perf_counter();data,info=b.corpus();old=json.loads((R/'prior_manifest.json').read_text());assert all(info[k]['sha256']==old['splits'][k]['sha256'] for k in info);print('independent cases',check(),flush=True);rows=[]
 for kind in ['char128','lexical2048']:
  if kind=='lexical2048':data,_=r.tokenize(data);b.V=2048
  for seed in ([801,802,803] if kind=='char128' else [1101,1102,1103]):
   m=b.LM();state=torch.load((R/'prior'/f'trained_dense_{seed}.pt') if kind=='char128' else R/f'lexical_{seed}.pt',weights_only=True,map_location='cpu');m.load_state_dict(state['state_dict'] if kind=='char128' else state)
   tr,_,_,w=r.features(m,data['train'],seed+22000,4);x,y,z,w=r.features(m,data['test'],seed+11000,8 if kind=='char128' else 2);xq,wq,sx,sw=r.quant(x,w,8);idx=np.argsort(-((tr**2).mean(0)*(w**2).mean(0)));xq=np.ascontiguousarray(xq[:,idx]);wq=np.ascontiguousarray(wq[:,idx]);wp=r.prep(wq);zi=xq.astype(np.int32)@wq.astype(np.int32).T
   for k in [1,5,10]:
    ref=r.order(zi,k)
    sample=xq[::max(1,len(xq)//128)][:128];g=np.random.default_rng(seed+k);ps=[8,16,24,32,40];fn={p:(lambda p=p,tail=(wq[:,p:].astype(np.int64)**2).sum(1):sliced_pre(sample,wq,tail,p,k)) for p in ps};fn[48]=lambda:r.head(sample,wp,8,k,3);stats={}
    for p in ps:
     o,st=sliced(xq,wq,p,k);assert np.array_equal(o,ref),(kind,seed,p,k);stats[p]=st.mean(0)
    stats[48]=[len(wq)*48,0,0,len(wq)]
    ts={p:[] for p in fn}
    for f in fn.values():f()
    for _ in range(11):
     for p in g.permutation(list(fn)):
      t=time.perf_counter_ns();fn[p]();ts[p].append((time.perf_counter_ns()-t)/len(sample)/1000)
    for p in fn:rows.append(dict(kind=kind,seed=seed,prefix=p,k=k,n=len(x),v=len(w),match=1.,mac_ratio=float(stats[p][0]/(len(w)*48)),bound_checks=float(stats[p][1]),pruned_ratio=float(stats[p][2]/len(w)),us=float(np.median(ts[p])),p10=float(np.quantile(ts[p],.1)),p90=float(np.quantile(ts[p],.9))))
   print(kind,seed,flush=True)
 r.write('sliced.csv',rows);print('DONE',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
