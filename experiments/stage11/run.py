import base as b
import numpy as np,torch,ctypes as ct,time,json,math,csv,sys,re,collections
from pathlib import Path
from torch.nn import functional as F
R=Path(__file__).parent;lib=ct.CDLL(str(R/'head.so'));P=ct.c_void_p;I=ct.c_int
lib.batch_topk.argtypes=[P]*5+[I]*6+[P]*2;lib.batch_topk.restype=None

def prep(w):
 w=np.ascontiguousarray(w,dtype=np.int16);return w,np.maximum(w,0).sum(1,dtype=np.int32),np.minimum(w,0).sum(1,dtype=np.int32),w.sum(1,dtype=np.int32)
def head(x,wp,bits,k,mode):
 x=np.ascontiguousarray(x,dtype=np.int16);w,*m=wp;out=np.empty((len(x),k),np.int32);st=np.zeros((len(x),6),np.int64)
 lib.batch_topk(*[a.ctypes.data for a in [x,w,*m]],len(x),x.shape[1],len(w),bits,k,mode,out.ctypes.data,st.ctypes.data);return out,st

def quant(x,w,bits):
 Q=(1<<(bits-1))-1;sx=np.maximum(np.abs(x).max(1,keepdims=True),1e-12)/Q;sw=max(float(np.abs(w).max()),1e-12)/Q
 return np.clip(np.rint(x/sx),-Q,Q).astype(np.int16),np.clip(np.rint(w/sw),-Q,Q).astype(np.int16),sx,sw

def order(z,k):return np.sort(np.argsort(-z,axis=1,kind='stable')[:,:k],axis=1)
def write(name,rows):
 with (R/name).open('w') as f:wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def independent():
 rng=np.random.default_rng(111);count=0
 for bits in [2,3,4,6,8]:
  Q=(1<<(bits-1))-1
  for d in [1,3,13]:
   w=rng.integers(-Q,Q+1,(19,d),dtype=np.int16);x=rng.integers(-Q,Q+1,(51,d),dtype=np.int16);z=x.astype(np.int32)@w.astype(np.int32).T
   for k in [1,3,19]:
    ref=order(z,k)
    for mode in range(4):
     out,_=head(x,prep(w),bits,k,mode);assert np.array_equal(out,ref),(bits,d,k,mode);count+=len(x)
 return count
@torch.no_grad()
def features(m,data,seed,n=16):
 m.eval();xs=[];ys=[];zs=[]
 for x,y in b.batches(data,seed,n):
  h=m.emb(x)+m.pos(torch.arange(x.shape[1]));
  for bl in m.blocks:h,_=bl(h)
  h=m.norm(h);z=m.head(h);xs.append(h.reshape(-1,b.D).numpy());ys.append(y.flatten().numpy());zs.append(z.reshape(-1,b.V).numpy())
 return np.concatenate(xs),np.concatenate(ys),np.concatenate(zs),m.head.weight.detach().numpy().copy()

def metrics(x,y,z,w,seed,kind,quality,work,timing):
 n,d=x.shape;v=len(w);base_nll=float(F.cross_entropy(torch.from_numpy(z),torch.from_numpy(y)))
 for bits in [4,6,8]:
  xq,wq,sx,sw=quant(x,w,bits);wp=prep(wq);zi=xq.astype(np.int32)@wq.astype(np.int32).T;zq=zi.astype(np.float32)*sx*sw
  quality.append(dict(kind=kind,seed=seed,bits=bits,n=n,v=v,d=d,fp_nll=base_nll,q_nll=float(F.cross_entropy(torch.from_numpy(zq),torch.from_numpy(y))),fp_acc=float((z.argmax(1)==y).mean()),q_acc=float((zi.argmax(1)==y).mean()),fp_argmax_agree=float((z.argmax(1)==zi.argmax(1)).mean())))
  for k in [1,5,10]:
   ref=order(zi,k)
   for mode in [0,1,2,3]:
    out,st=head(xq,wp,bits,k,mode);assert np.array_equal(out,ref),(kind,seed,bits,k,mode)
    work.append(dict(kind=kind,seed=seed,bits=bits,k=k,mode=mode,n=n,v=v,d=d,match=float(np.mean(np.all(out==ref,axis=1))),bit_lane_ratio=float(st[:,0].mean()/(v*d*bits)),actual_bit_add_ratio=float(st[:,5].mean()/(v*d*bits)),stages=float(st[:,1].mean()),pruned=float(st[:,2].mean()/v),bound_checks=float(st[:,3].mean()),refine_ratio=float(st[:,4].mean()/(v*d))))
   if bits==8 and k in [1,5]:
    sample=xq[::max(1,n//128)][:128];rng=np.random.default_rng(seed+k);arr={i:[] for i in range(4)}
    for mode in arr:head(sample,wp,bits,k,mode)
    for _ in range(11):
     for mode in rng.permutation(4):
      t=time.perf_counter_ns();head(sample,wp,bits,k,int(mode));arr[mode].append((time.perf_counter_ns()-t)/len(sample)/1000)
    for mode,ts in arr.items():timing.append(dict(kind=kind,seed=seed,bits=bits,k=k,mode=mode,us_per_token=float(np.median(ts)),p10=float(np.quantile(ts,.1)),p90=float(np.quantile(ts,.9)),tokens=len(sample),repeats=len(ts)))

def tokenize(data,size=2048):
 def pieces(t):return re.findall(r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]',bytes(t.tolist()).decode('ascii'))
 train=pieces(data['train']);counts=collections.Counter(s for s in train if len(s)>1);vocab={s:i+128 for i,(s,_) in enumerate(counts.most_common(size-128))}
 def enc(p):return torch.tensor([a for s in p for a in ([vocab[s]] if s in vocab else [ord(c) for c in s])],dtype=torch.long)
 return {k:enc(train if k=='train' else pieces(t)) for k,t in data.items()},vocab

def main(which):
 start=time.perf_counter();data,info=b.corpus();old=json.loads((R/'prior_manifest.json').read_text());assert all(info[k]['sha256']==old['splits'][k]['sha256'] for k in info);quality=[];work=[];timing=[];training=[];print('independent cases',independent(),flush=True)
 if which=='char':
  for seed in [801,802,803]:
   m=b.LM();obj=torch.load(R/'prior'/f'trained_dense_{seed}.pt',weights_only=True,map_location='cpu');m.load_state_dict(obj['state_dict']);metrics(*features(m,data['test'],seed+11000,8),seed,'char128',quality,work,timing);print('char',seed,flush=True)
 else:
  data,vocab=tokenize(data);b.V=128+len(vocab);(R/'vocab.json').write_text(json.dumps(vocab));print('lexical vocab',b.V,'sizes',[(k,len(v)) for k,v in data.items()],flush=True)
  for seed in [1101,1102,1103]:
   torch.manual_seed(seed);m=b.LM();sec=b.train(m,data['train'],240,seed+1000,.003);torch.save(m.state_dict(),R/f'lexical_{seed}.pt');print('trained',seed,sec,flush=True);training.append(dict(seed=seed,seconds=sec,steps=240,params=sum(p.numel() for p in m.parameters()),v=b.V,train_tokens=240*b.B*b.T));metrics(*features(m,data['test'],seed+11000,2),seed,'lexical2048',quality,work,timing);print('evaluated',seed,flush=True);write(f'{which}_train.csv',training)
  
  
  
  
  
 write(f'{which}_quality.csv',quality);write(f'{which}_work.csv',work);write(f'{which}_timing.csv',timing);print('DONE',which,time.perf_counter()-start,flush=True)
if __name__=='__main__':main(sys.argv[1])
