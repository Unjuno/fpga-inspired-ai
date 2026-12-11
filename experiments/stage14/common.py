import os
for key in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[key]='1'
import base as b
import torch, numpy as np, time, math, json, csv, copy, pathlib, sys, random, resource
from torch.nn import functional as F
from threadpoolctl import threadpool_info
R=pathlib.Path(__file__).parent
SEEDS=(1101,1102,1103)

def save(name,rows):
 with open(R/name,'w') as f:
  wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def timed(fns,repeats=15,warm=2,seed=1):
 for f in fns.values():
  for _ in range(warm):f()
 t={k:[] for k in fns};rng=random.Random(seed)
 for _ in range(repeats):
  ks=list(fns);rng.shuffle(ks)
  for k in ks:
   st=time.perf_counter_ns();fns[k]();t[k].append((time.perf_counter_ns()-st)/1e6)
 return {k:dict(ms=float(np.median(v)),p10_ms=float(np.quantile(v,.1)),p90_ms=float(np.quantile(v,.9)),repeats=len(v)) for k,v in t.items()}

def mask(q,k,offset=0,qstart=0,kstart=0):return (torch.arange(k)+kstart)[None,:] <= (torch.arange(q)+qstart+offset)[:,None]
def dense(q,k,v,offset):
 s=(q@k.transpose(-1,-2))*(q.shape[-1]**-.5)
 if q.shape[-2]>1 or offset<k.shape[-2]-1:s=s.masked_fill(~mask(q.shape[-2],k.shape[-2],offset),-torch.inf)
 return s.softmax(-1)@v

def sdpa(q,k,v,offset):
 nq,nk=q.shape[-2],k.shape[-2]
 if offset==0 and nq==nk:return F.scaled_dot_product_attention(q,k,v,is_causal=True)
 if nq==1 and offset==nk-1:return F.scaled_dot_product_attention(q,k,v)
 return F.scaled_dot_product_attention(q,k,v,attn_mask=mask(nq,nk,offset))

def row_chunk(q,k,v,offset,tile=128):
 out=torch.empty_like(q);nq,nk=q.shape[-2],k.shape[-2]
 for i in range(0,nq,tile):
  j=min(i+tile,nq);end=min(nk,offset+j)
  out[...,i:j,:]=dense(q[...,i:j,:],k[...,:end,:],v[...,:end,:],offset+i)
 return out

def online(q,k,v,offset,tileq=128,tilek=128):
 nq,nk=q.shape[-2],k.shape[-2];out=torch.empty_like(q);scale=q.shape[-1]**-.5
 for i in range(0,nq,tileq):
  j=min(nq,i+tileq);qq=q[...,i:j,:];shape=qq.shape[:-1]+(1,)
  m=torch.full(shape,-torch.inf,dtype=q.dtype);l=torch.zeros_like(m);a=torch.zeros_like(qq)
  for p in range(0,min(nk,j+offset),tilek):
   e=min(nk,j+offset,p+tilek);s=(qq@k[...,p:e,:].transpose(-1,-2))*scale
   if e-1>i+offset:s=s.masked_fill(~mask(j-i,e-p,offset,i,p),-torch.inf)
   nm=torch.maximum(m,s.amax(-1,keepdim=True));alpha=torch.exp(m-nm);w=torch.exp(s-nm)
   a=a*alpha+w@v[...,p:e,:];l=l*alpha+w.sum(-1,keepdim=True);m=nm
  out[...,i:j,:]=a/l
 return out

class VocabCE(torch.autograd.Function):
 @staticmethod
 def forward(ctx,h,w,y,tile):
  lse=h.new_full((len(h),),-torch.inf)
  for p in range(0,len(w),tile):
   z=h@w[p:p+tile].T;lse=torch.logaddexp(lse,torch.logsumexp(z,dim=1))
  target=(h*w[y]).sum(1);ctx.save_for_backward(h,w,y,lse);ctx.tile=tile
  return (lse-target).mean()
 @staticmethod
 def backward(ctx,g):
  h,w,y,lse=ctx.saved_tensors;n=len(h);dh=torch.zeros_like(h);dw=torch.empty_like(w)
  for p in range(0,len(w),ctx.tile):
   block=w[p:p+ctx.tile];z=h@block.T;z.sub_(lse[:,None]).exp_();ids=((y>=p)&(y<p+len(block))).nonzero(as_tuple=True)[0];z[ids,y[ids]-p]-=1;z.mul_(g/n)
   dh.add_(z@block);dw[p:p+len(block)]=z.T@h
  return dh,dw,None,None
class TokenCE(torch.autograd.Function):
 @staticmethod
 def forward(ctx,h,w,y,tile):
  tot=h.new_zeros(())
  for p in range(0,len(h),tile):tot+=F.cross_entropy(h[p:p+tile]@w.T,y[p:p+tile],reduction='sum')
  ctx.save_for_backward(h,w,y);ctx.tile=tile;return tot/len(h)
 @staticmethod
 def backward(ctx,g):
  h,w,y=ctx.saved_tensors;dh=torch.empty_like(h);dw=torch.zeros_like(w)
  for p in range(0,len(h),ctx.tile):
   x=h[p:p+ctx.tile];target=y[p:p+ctx.tile];z=(x@w.T).softmax(-1);z[torch.arange(len(x)),target]-=1;z.mul_(g/len(h));dh[p:p+len(x)]=z@w;dw.add_(z.T@x)
  return dh,dw,None,None

def ce(h,w,y,method):
 if method=='dense':return F.cross_entropy(h@w.T,y)
 if method=='vocab512':return VocabCE.apply(h,w,y,512)
 if method=='token64':return TokenCE.apply(h,w,y,64)
 raise ValueError(method)

def hidden(m,x):
 h=m.emb(x)+m.pos(torch.arange(x.shape[1]))
 for bl in m.blocks:h,_=bl(h)
 return m.norm(h).reshape(-1,b.D)

def read_data():
 data,info=b.corpus();old=json.loads((R/'prior_manifest.json').read_text());assert all(info[k]['sha256']==old['splits'][k]['sha256'] for k in info)
 import re
 vocab=json.loads((R/'vocab.json').read_text());b.V=128+len(vocab)
 def enc(t):
  pieces=re.findall(r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]',bytes(t.tolist()).decode('ascii'))
  return torch.tensor([a for s in pieces for a in ([vocab[s]] if s in vocab else [ord(c) for c in s])],dtype=torch.long)
 return {k:enc(t) for k,t in data.items()}

def previous(seed,long=False):
 old=torch.load(R/'prior'/f'lexical_{seed}.pt',map_location='cpu',weights_only=True);m=b.LM()
 if long:
  with torch.no_grad():m.pos.weight[:len(old['pos.weight'])].copy_(old.pop('pos.weight'))
  a=m.load_state_dict(old,strict=False);assert a.missing_keys==['pos.weight'] and not a.unexpected_keys
 else:m.load_state_dict(old)
 return m

@torch.no_grad()
def model_logits(m,x,method):
 t=x.shape[1];h=m.emb(x)+m.pos(torch.arange(t));fn={'dense':dense,'sdpa':sdpa,'row128':row_chunk,'online128':online}[method]
 for bl in m.blocks:
  q,k,v=bl.qkv(bl.n1(h)).reshape(len(x),t,3,4,b.D//4).permute(2,0,3,1,4).unbind(0)
  a=fn(q,k,v,0).transpose(1,2).reshape(len(x),t,b.D);h=h+bl.proj(a);h=h+bl.ff(bl.n2(h))
 return m.head(m.norm(h))

@torch.no_grad()
def model_attn(m,data,seed,rows,timings):
 m.eval();bs=b.batches(data,seed+25100,8);methods=['dense','sdpa','row128','online128'];acc={k:dict(err=0.,mismatch=0,loss=0.,n=0) for k in methods}
 for x,y in bs:
  ref=m(x)
  for k in methods:
   z=model_logits(m,x,k);r=acc[k];r['err']=max(r['err'],float((z-ref).abs().max()));r['mismatch']+=int((z.argmax(-1)!=ref.argmax(-1)).sum());r['loss']+=float(F.cross_entropy(z.reshape(-1,b.V),y.flatten(),reduction='sum'));r['n']+=y.numel()
 for k,r in acc.items():
  assert r['err']<1e-4,r
  rows.append(dict(seed=seed,T=b.T,method=k,max_logit_error=r['err'],argmax_mismatch=r['mismatch'],tokens=r['n'],nll=r['loss']/r['n'],ppl=math.exp(r['loss']/r['n'])))
 x=bs[0][0]
 for k,r in timed({k:lambda k=k:model_logits(m,x,k) for k in methods},repeats=15,seed=seed).items():timings.append(dict(seed=seed,T=b.T,B=len(x),method=k,**r))

@torch.no_grad()
def cache_run(m,x,method,steps):
 B,T=x.shape;pre=T-steps;z,cs=m(x[:,:pre],use_cache=True);outs=[z[:,-1:]]
 if method=='static':
  buffers=[]
  for k,v in cs:
   kk=k.new_empty((B,4,T,b.D//4));vv=v.new_empty(kk.shape);kk[:,:,:pre].copy_(k);vv[:,:,:pre].copy_(v);buffers.append((kk,vv))
 for i in range(pre,T):
  if method=='cat':z,cs=m(x[:,i:i+1],cs,use_cache=True)
  else:
   h=m.emb(x[:,i:i+1])+m.pos(torch.tensor([i]))
   for bl,(kk,vv) in zip(m.blocks,buffers):
    q,k,v=bl.qkv(bl.n1(h)).reshape(B,1,3,4,b.D//4).permute(2,0,3,1,4).unbind(0);kk[:,:,i:i+1].copy_(k);vv[:,:,i:i+1].copy_(v)
    a=F.scaled_dot_product_attention(q,kk[:,:,:i+1],vv[:,:,:i+1]).transpose(1,2).reshape(B,1,b.D);h=h+bl.proj(a);h=h+bl.ff(bl.n2(h))
   z=m.head(m.norm(h))
  outs.append(z)
 return torch.cat(outs,dim=1)

@torch.no_grad()
def cache_experiment(m,data,seed,rows):
 for batch in (1,4):
  x=b.batches(data,seed+35100,1)[0][0][:batch];steps=b.T//2
  a=cache_run(m,x,'cat',steps);c=cache_run(m,x,'static',steps);e=float((a-c).abs().max());assert e<1e-4
  ti=timed({k:lambda k=k:cache_run(m,x,k,steps) for k in ('cat','static')},repeats=7,warm=1,seed=seed)
  unit=batch*b.N*2*b.D*4;pre=b.T-steps
  # copies attributable only to cache updates, excluding initial QKV materialization for both
  cat=unit*sum(range(pre+1,b.T+1));static=unit*(pre+steps)
  for k,r in ti.items():rows.append(dict(seed=seed,T=b.T,B=batch,steps=steps,method=k,max_logit_error=e,mismatch=int((a.argmax(-1)!=c.argmax(-1)).sum()),cache_update_write_bytes=cat if k=='cat' else static,**r))

def train_ce(m,bs,method,lr=.001):
 m.train();opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01);t=time.perf_counter();losses=[]
 for x,y in bs:
  opt.zero_grad(set_to_none=True);h=hidden(m,x);loss=ce(h,m.head.weight,y.flatten(),method);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();losses.append(float(loss.detach()))
 return time.perf_counter()-t,np.mean(losses)

def training_compare(m,data,seed,rows,checks):
 tr=b.batches(data['train'],seed+45100,40);te=b.batches(data['test'],seed+55100,12);methods=['dense','vocab512','token64'];random.Random(seed).shuffle(methods);models={};results={};grad={}
 for k in methods:
  mm=copy.deepcopy(m);sec,loss=train_ce(mm,tr,k);ev=b.evaluate(mm,te);models[k]=mm;results[k]=(sec,loss,ev)
  mm=copy.deepcopy(m);x,y=tr[0];loss0=ce(hidden(mm,x),mm.head.weight,y.flatten(),k);loss0.backward();grad[k]=(float(loss0.detach()),{name:p.grad.detach().clone() for name,p in mm.named_parameters()})
 for k in methods:
  sec,loss,ev=results[k];ds=results['dense'][2][0];dif=max(float((grad[k][1][n]-p).abs().max()) for n,p in grad['dense'][1].items());assert dif<1e-5,(k,dif)
  pmax=max(float((p-models['dense'].state_dict()[n]).abs().max()) for n,p in models[k].state_dict().items());assert abs(ev[0]-ds)<1e-3
  n=b.B*b.T;v=b.V;tile=n*v if k=='dense' else n*min(v,512) if k=='vocab512' else min(n,64)*v
  rows.append(dict(seed=seed,T=b.T,B=b.B,V=v,method=k,steps=len(tr),train_seconds=sec,train_nll=loss,test_nll=ev[0],test_ppl=math.exp(ev[0]),test_tokens=ev[2],one_logit_tile_bytes=tile*4,max_param_difference=pmax))
  checks.append(dict(seed=seed,method=k,loss_diff=abs(grad[k][0]-grad['dense'][0]),max_grad_diff=dif))

def model_main(seed):
 t=time.perf_counter();a=[];mt=[];cache=[];tr=[];checks=[];adapt=[];data=read_data();b.T=48;b.B=4;m=previous(seed);model_attn(m,data['test'],seed,a,mt)
 b.T=256;torch.manual_seed(seed+12000);m=previous(seed,long=True);sec=b.train(m,data['train'],80,seed+12000,.0015);ev=b.evaluate(m,b.batches(data['val'],seed+12100,8));adapt.append(dict(seed=seed,steps=80,seconds=sec,params=sum(p.numel() for p in m.parameters()),T=b.T,B=b.B,val_nll=ev[0]));torch.save(m.state_dict(),R/f'context256_{seed}.pt');print('adapted',seed,sec,flush=True)
 model_attn(m,data['test'],seed,a,mt);cache_experiment(m,data['test'],seed,cache);training_compare(m,data,seed,tr,checks)
 for name,rows in [('model_attention',a),('model_timing',mt),('cache',cache),('training',tr),('training_checks',checks),('adapt',adapt)]:save(f'{name}_{seed}.csv',rows)
 print('model DONE',seed,time.perf_counter()-t,flush=True)
