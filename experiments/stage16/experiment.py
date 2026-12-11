#!/usr/bin/env python3
"""Stage 16: modern decoder operator screening, CPU."""
import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import ast,sysconfig,pathlib,hashlib,re,math,time,copy,csv,json,random,platform,argparse
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits,threadpool_info
threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
R=pathlib.Path(__file__).resolve().parent
V=2048;H=4;G=2;D=96;L=3;MID=192;T=64;B=4;SEEDS=[1601,1602,1603];STEPS=280;FT=40

def corpus():
 root=pathlib.Path(sysconfig.get_path('stdlib'));groups={}
 for p in sorted(root.rglob('*.py')):
  r=p.relative_to(root);parts=r.parts
  if len(parts)>4 or any(x in ('site-packages','dist-packages','test','tests','__pycache__','idlelib','tkinter','turtledemo','ensurepip','venv') for x in parts):continue
  try:a=ast.parse(p.read_text(encoding='utf8'))
  except (SyntaxError,UnicodeError,OSError):continue
  docs=[]
  for n in ast.walk(a):
   if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
    s=ast.get_docstring(n,clean=True)
    if s and len(s)>=60:docs.append(s.encode('ascii','replace').decode())
  if docs:groups.setdefault(parts[0] if len(parts)>1 else p.stem,[]).append('\n\n'.join(docs)+'\n\n')
 split={k:[] for k in ('train','val','test')};names={k:[] for k in split}
 for g,ds in sorted(groups.items()):
  h=int(hashlib.sha256(g.encode()).hexdigest()[:8],16)%10;k='train' if h<8 else ('val' if h==8 else 'test');split[k].extend(ds);names[k].append(g)
 texts={k:''.join(v) for k,v in split.items()}
 from collections import Counter
 pat=r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]'
 train=re.findall(pat,texts['train']);counts=Counter(s for s in train if len(s)>1);vocab={s:i+128 for i,(s,_) in enumerate(sorted(counts.items(),key=lambda t:(-t[1],t[0]))[:V-128])}
 data={k:torch.tensor([a for s in re.findall(pat,v) for a in ([vocab[s]] if s in vocab else [ord(c) for c in s])],dtype=torch.long) for k,v in texts.items()}
 info={k:{'tokens':len(data[k]),'sha256':hashlib.sha256(texts[k].encode()).hexdigest(),'groups':names[k]} for k in data}
 (R/'manifest.json').write_text(json.dumps(info,indent=2));(R/'vocab.json').write_text(json.dumps(vocab,sort_keys=True));return data

def batches(x,seed,n,B=B,T=T):
 g=torch.Generator().manual_seed(seed);starts=torch.randint(0,len(x)-T,(n,B),generator=g);a=x[starts[:,:,None]+torch.arange(T+1)];return [(z[:,:-1],z[:,1:]) for z in a]
class Norm(nn.Module):
 def __init__(self,d):super().__init__();self.g=nn.Parameter(torch.ones(d));self.fold=False
 def forward(self,x):
  z=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5)
  return z if self.fold else z*self.g

def linear(w):
 l=nn.Linear(w.shape[1],w.shape[0],bias=False);l.weight.data.copy_(w);return l

def rope(x,co,si):
 a,b=x[...,0::2],x[...,1::2];return torch.stack((a*co-b*si,a*si+b*co),dim=-1).flatten(-2)
class Attention(nn.Module):
 def __init__(self,d,g=G,h=H):
  super().__init__();self.d=d;self.h=h;self.g=g;self.qd=self.vd=d//h;self.scale=self.qd**-.5
  self.q=nn.Linear(d,h*self.qd,bias=False);self.k=nn.Linear(d,g*self.qd,bias=False);self.v=nn.Linear(d,g*self.vd,bias=False);self.o=nn.Linear(h*self.vd,d,bias=False);self.pack=None
  freqs=10000.**(-2*torch.arange(self.qd//2).float()/self.qd);self.register_buffer('freq',freqs);self._tables()
 def _tables(self):
  a=torch.arange(2048).float()[:,None]*self.freq[None,:]
  for n,z in [('co',a.cos()),('si',a.sin())]:
   if hasattr(self,n):setattr(self,n,z)
   else:self.register_buffer(n,z,persistent=False)
 def project(self,x,offset):
  b,t,_=x.shape
  if self.pack is None:q,k,v=self.q(x),self.k(x),self.v(x)
  else:q,k,v=self.pack(x).split([self.h*self.qd,self.g*self.qd,self.g*self.vd],dim=-1)
  q=q.reshape(b,t,self.h,self.qd).transpose(1,2);k=k.reshape(b,t,self.g,self.qd).transpose(1,2);v=v.reshape(b,t,self.g,self.vd).transpose(1,2)
  co=self.co[offset:offset+t][None,None];si=self.si[offset:offset+t][None,None];return rope(q,co,si),rope(k,co,si),v
 def forward(self,x,cache=None,offset=0):
  b,t,_=x.shape;q,k,v=self.project(x,offset)
  if cache is not None:
   kc,vc=cache;kc[:,:,offset:offset+t].copy_(k);vc[:,:,offset:offset+t].copy_(v);k=kc[:,:,:offset+t];v=vc[:,:,:offset+t]
  if self.g!=self.h:k2=k.repeat_interleave(self.h//self.g,dim=1);v2=v.repeat_interleave(self.h//self.g,dim=1)
  else:k2,v2=k,v
  if t>1 and offset>0:mask=torch.arange(offset+t)[None,:]<=torch.arange(offset,offset+t)[:,None]
  else:mask=None
  a=F.scaled_dot_product_attention(q,k2,v2,attn_mask=mask,is_causal=t>1 and offset==0,scale=self.scale).transpose(1,2).reshape(b,t,self.h*self.vd)
  return self.o(a)
 def pack_qkv(self):
  self.pack=linear(torch.cat([self.q.weight,self.k.weight,self.v.weight]));self.q=self.k=self.v=None
class FF(nn.Module):
 def __init__(self,d,m):
  super().__init__();self.d=d;self.m=m;self.gate=nn.Linear(d,m,bias=False);self.up=nn.Linear(d,m,bias=False);self.down=nn.Linear(m,d,bias=False);self.pack=None
 def act(self,x):
  g,u=(self.gate(x),self.up(x)) if self.pack is None else self.pack(x).split(self.m,-1)
  return F.silu(g)*u
 def forward(self,x):return self.down(self.act(x))
 def pack_gu(self):self.pack=linear(torch.cat([self.gate.weight,self.up.weight]));self.gate=self.up=None
class Hybrid(nn.Module):
 def __init__(self,ff,a,b):super().__init__();self.ff=ff;self.a=linear(a);self.b=linear(b)
 def forward(self,x):return self.ff(x)+self.b(self.a(x))
class Block(nn.Module):
 def __init__(self,d,m):super().__init__();self.n1=Norm(d);self.att=Attention(d);self.n2=Norm(d);self.ff=FF(d,m)
 def forward(self,x,cache=None,offset=0):
  x=x+self.att(self.n1(x),cache,offset);return x+self.ff(self.n2(x))
class LM(nn.Module):
 def __init__(self,d=D,m=MID):
  super().__init__();self.d=d;self.emb=nn.Embedding(V,d);self.blocks=nn.ModuleList([Block(d,m) for _ in range(L)]);self.norm=Norm(d);self.apply(self.init)
 @staticmethod
 def init(m):
  if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,std=.02)
 def forward(self,x,caches=None,offset=0,last=False):
  z=self.emb(x)
  for i,b in enumerate(self.blocks):z=b(z,None if caches is None else caches[i],offset)
  if last:z=z[:,-1:]
  return F.linear(self.norm(z),self.emb.weight)
 def caches(self,B,cap):return [(torch.empty(B,b.att.g,cap,b.att.qd),torch.empty(B,b.att.g,cap,b.att.vd)) for b in self.blocks]

def save(name,rows):
 if rows:
  with (R/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@torch.no_grad()
def evaluate(m,bs):
 m.eval();nll=0.;n=0;correct=0
 for x,y in bs:
  z=m(x);nll+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));n+=y.numel();correct+=int((z.argmax(-1)==y).sum())
 return nll/n,correct/n,n

def train(m,bs):
 opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);m.train();s=time.perf_counter()
 for i,(x,y) in enumerate(bs):
  opt.param_groups[0]['lr']=.002*(.5+.5*(1-i/len(bs)));opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
 return time.perf_counter()-s
@torch.no_grad()
def calibrate(m,bs):
 aa=[[] for _ in m.blocks];ff=[[] for _ in m.blocks];handles=[]
 for i,b in enumerate(m.blocks):
  handles.append(b.att.register_forward_pre_hook(lambda mod,args,i=i:aa[i].append(args[0].flatten(0,1).detach().clone())))
  handles.append(b.ff.register_forward_pre_hook(lambda mod,args,i=i:ff[i].append(args[0].flatten(0,1).detach().clone())))
 m.eval()
 for x,_ in bs:m(x)
 for h in handles:h.remove()
 return [torch.cat(x) for x in aa],[torch.cat(x) for x in ff]

def choose_idx(score,n):return score.topk(n).indices.sort().values
@torch.no_grad()
def ffnmap(ff,x,method,k):
 w=ff.down.weight;act=ff.act(x);target=act@w.T
 if method=='random':idx=torch.randperm(ff.m,generator=torch.Generator().manual_seed(918))[:k].sort().values
 elif method=='magnitude':idx=choose_idx(w.square().sum(0)*(ff.gate.weight.square().sum(1)+ff.up.weight.square().sum(1)),k)
 else:idx=choose_idx(act.square().mean(0)*w.square().sum(0),k)
 p=FF(ff.d,k);p.gate.weight.copy_(ff.gate.weight[idx]);p.up.weight.copy_(ff.up.weight[idx]);p.down.weight.copy_(w[:,idx])
 if method=='refit':
  a=act[:,idx];ridge=.001*(a.square().sum()/k+1e-9);p.down.weight.copy_(torch.linalg.solve(a.T@a+ridge*torch.eye(k),a.T@target).T)
 if method=='hybrid':
  r=48;res=target-p(x);ridge=.001*(x.square().sum()/ff.d+1e-9);wres=torch.linalg.solve(x.T@x+ridge*torch.eye(ff.d),x.T@res).T;u,s,vh=torch.linalg.svd(wres,full_matrices=False);a=s[:r,None].sqrt()*vh[:r];b=u[:,:r]*s[:r].sqrt();p=Hybrid(p,a,b)
 return p
@torch.no_grad()
def attmap(a,x,mode):
 d=a.d;oldq=a.qd;oldv=a.vd;g=a.g;h=a.h
 if mode=='mqa':
  z=copy.deepcopy(a);z.g=1;z.k=linear(a.k.weight.reshape(g,oldq,d).mean(0));z.v=linear(a.v.weight.reshape(g,oldv,d).mean(0));return z
 z=copy.deepcopy(a)
 kp=mode in ('k_prefix','k_score','joint_prefix','joint_score');vp=mode in ('v_pca','joint_prefix','joint_score')
 if kp:
  q=a.q(x).reshape(-1,h,oldq//2,2);k=a.k(x).reshape(-1,g,oldq//2,2)
  score=q.square().sum(-1).mean((0,1))*k.square().sum(-1).mean((0,1))
  ids=torch.arange(oldq//4) if 'prefix' in mode else choose_idx(score,oldq//4)
  ix=torch.stack([2*ids,2*ids+1],-1).flatten();z.qd=len(ix);z.freq=a.freq[ids].clone();z._tables();z.q=linear(a.q.weight.reshape(h,oldq,d)[:,ix].reshape(h*z.qd,d));z.k=linear(a.k.weight.reshape(g,oldq,d)[:,ix].reshape(g*z.qd,d))
 if vp:
  vv=a.v(x).reshape(-1,g,oldv);ws=a.v.weight.reshape(g,oldv,d);ow=a.o.weight.reshape(d,h,oldv);vweights=[];oweights=[];r=oldv//2;bases=[]
  for j in range(g):
   _,_,vh=torch.linalg.svd(vv[:,j],full_matrices=False);basis=vh[:r].T;bases.append(basis);vweights.append(basis.T@ws[j])
  for j in range(h):oweights.append(ow[:,j]@bases[j//(h//g)])
  z.vd=r;z.v=linear(torch.cat(vweights,0));z.o=linear(torch.cat(oweights,1))
 return z
@torch.no_grad()
def convert(m,cal,mode):
 aa,ff=cal;z=copy.deepcopy(m)
 if mode.startswith('ff_'):
  method=mode[3:];k=64 if method=='hybrid' else 96
  for i,b in enumerate(z.blocks):b.ff=ffnmap(b.ff,ff[i],method,k)
 elif mode.startswith('hetero'):
  keep=int(mode[-1]);
  for i,b in enumerate(z.blocks):
   if i!=keep:b.ff=ffnmap(b.ff,ff[i],'refit',48)
 elif mode in ('k_prefix','k_score','v_pca','joint_prefix','joint_score','mqa'):
  for i,b in enumerate(z.blocks):b.att=attmap(b.att,aa[i],mode)
 else:raise ValueError(mode)
 return z
@torch.no_grad()
def exactmap(m,mode):
 z=copy.deepcopy(m)
 for b in z.blocks:
  if mode in ('norm','all'):
   g=b.n1.g.detach();b.att.q.weight.mul_(g);b.att.k.weight.mul_(g);b.att.v.weight.mul_(g);b.n1.fold=True
   g=b.n2.g.detach();b.ff.gate.weight.mul_(g);b.ff.up.weight.mul_(g);b.n2.fold=True
  if mode in ('qkv','all'):b.att.pack_qkv()
  if mode in ('gateup','all'):b.ff.pack_gu()
 return z

def costs(m):
 params=sum(p.numel() for p in m.parameters());mac=0;cache=0
 for b in m.blocks:
  a=b.att;cache+=a.g*(a.qd+a.vd)
  mac+=a.d*(a.h*a.qd+a.g*a.qd+a.g*a.vd+a.h*a.vd)
  f=b.ff
  if isinstance(f,Hybrid):mac+=3*f.ff.d*f.ff.m+f.a.weight.numel()+f.b.weight.numel()
  else:mac+=3*f.d*f.m
 return params,mac,cache
@torch.no_grad()
def timings(models,seed):
 rows=[];gen=torch.Generator().manual_seed(seed+919);rng=random.Random(seed)
 for batch,t in [(1,64),(4,64),(1,256)]:
  x=torch.randint(V,(batch,t+1),generator=gen);cs={k:m.caches(batch,t+1) for k,m in models.items()};
  for k,m in models.items():m.eval();m(x[:,:t],cs[k],0,last=True)
  funcs={k:lambda m=m,c=cs[k]:m(x[:,t:],c,t,last=True) for k,m in models.items()}
  for tag,fs in [('decode',funcs),('prefill',{k:lambda m=m:m(x[:,:t]) for k,m in models.items()})]:
   vals={k:[] for k in fs}
   for f in fs.values():f();f()
   for rep in range(9):
    keys=list(fs);rng.shuffle(keys)
    for k in keys:
     s=time.perf_counter_ns();fs[k]();vals[k].append((time.perf_counter_ns()-s)/1e6)
   for k,v in vals.items():rows.append(dict(seed=seed,mode=k,kind=tag,B=batch,T=t,ms=np.median(v),p10=np.quantile(v,.1),p90=np.quantile(v,.9)))
 return rows

def run(seed,data):
 torch.manual_seed(seed);m=LM();tr=batches(data['train'],seed+10000,STEPS);calbs=batches(data['train'],seed+20000,4);val=batches(data['val'],seed+30000,8);test=batches(data['test'],seed+40000,12);ft=batches(data['train'],seed+50000,FT)
 elapsed=train(m,tr);base0=evaluate(m,val)[0];cal=calibrate(m,calbs);models={'dense':m};rows=[];checks=[];sels=[]
 print('trained',seed,elapsed,base0,flush=True)
 modes=['ff_random','ff_magnitude','ff_contribution','ff_refit','ff_hybrid','hetero0','hetero1','hetero2','k_prefix','k_score','v_pca','joint_prefix','joint_score','mqa']
 for mode in modes:
  s=time.perf_counter();models[mode]=convert(m,cal,mode);secs=time.perf_counter()-s;nll=evaluate(models[mode],val)[0];sels.append(dict(seed=seed,mode=mode,val_nll=nll,convert_sec=secs))
 best_ff=min(modes[:8],key=lambda k:next(s['val_nll'] for s in sels if s['mode']==k));best_kv=min(['joint_prefix','joint_score','mqa'],key=lambda k:next(s['val_nll'] for s in sels if s['mode']==k))
 z=copy.deepcopy(models[best_ff]);
 for i,b in enumerate(z.blocks):b.att=copy.deepcopy(models[best_kv].blocks[i].att)
 models['joint_selected']=z
 print('selected',seed,best_ff,best_kv,flush=True)
 exact={k:exactmap(m,k) for k in ['qkv','gateup','norm','all']}
 with torch.no_grad():
  for mode,z in exact.items():
   err=0.;mis=0;n=0;cacheerr=0.
   for x,_ in test[:4]:
    a=m(x);b=z(x);err=max(err,float((a-b).abs().max()));mis+=int((a.argmax(-1)!=b.argmax(-1)).sum());n+=a.shape[0]*a.shape[1]
    c=z.caches(len(x),x.shape[1]);z(x[:,:-1],c,0);o=z(x[:,-1:],c,x.shape[1]-1);cacheerr=max(cacheerr,float((o-b[:,-1:]).abs().max()))
   checks.append(dict(seed=seed,mode=mode,max_logit_error=err,argmax_mismatch=mis,tokens=n,cache_max_error=cacheerr));assert err<1e-4 and cacheerr<1e-4
 with torch.no_grad():
  x=test[0][0][:1];
  for mode,z in models.items():
   f=z(x);c=z.caches(len(x),x.shape[1]);z(x[:,:-1],c,0);o=z(x[:,-1:],c,x.shape[1]-1);err=float((o-f[:,-1:]).abs().max());xx=x.clone();xx[:,32:]=torch.randint(V,xx[:,32:].shape);ce=float((z(xx)[:,:32]-f[:,:32]).abs().max());checks.append(dict(seed=seed,mode='audit_'+mode,max_logit_error=ce,argmax_mismatch=int((o.argmax(-1)!=f[:,-1:].argmax(-1)).sum()),tokens=1,cache_max_error=err));assert err<1e-4 and ce<1e-4,(mode,err,ce)
 for k,z in models.items():
  nll,acc,n=evaluate(z,test);p,mac,c=costs(z);rows.append(dict(seed=seed,mode=k,phase='zero',params=p,block_linear_mac=mac,cache_elements=c,test_nll=nll,test_ppl=math.exp(nll),acc=acc,tokens=n,train_sec=elapsed if k=='dense' else 0,chosen_ff=best_ff if k=='joint_selected' else '',chosen_kv=best_kv if k=='joint_selected' else ''))
 finalists=list(dict.fromkeys(['dense','ff_refit','ff_hybrid',best_ff,'mqa','joint_score',best_kv,'joint_selected']));adapt={}
 for k in finalists:
  z=copy.deepcopy(models[k]);sec=train(z,ft);nll,acc,n=evaluate(z,test);p,mac,c=costs(z);rows.append(dict(seed=seed,mode=k,phase='ft',params=p,block_linear_mac=mac,cache_elements=c,test_nll=nll,test_ppl=math.exp(nll),acc=acc,tokens=n,train_sec=sec,chosen_ff=best_ff if k=='joint_selected' else '',chosen_kv=best_kv if k=='joint_selected' else ''));adapt[k]=z
 torch.manual_seed(seed);narrow=LM(80,160);sec=train(narrow,tr+ft);nll,acc,n=evaluate(narrow,test);p,mac,c=costs(narrow);rows.append(dict(seed=seed,mode='narrow80',phase='scratch320',params=p,block_linear_mac=mac,cache_elements=c,test_nll=nll,test_ppl=math.exp(nll),acc=acc,tokens=n,train_sec=sec,chosen_ff='',chosen_kv=''))
 tm=timings({'dense':m,**exact,'ff_refit':models['ff_refit'],'ff_hybrid':models['ff_hybrid'],'joint_score':models['joint_score'],'mqa':models['mqa'],'joint_selected':models['joint_selected'],'narrow80':narrow},seed)
 save(f'raw_{seed}.csv',rows);save(f'checks_{seed}.csv',checks);save(f'search_{seed}.csv',sels);save(f'timings_{seed}.csv',tm)
 if seed==SEEDS[0]:torch.save(m.state_dict(),R/'dense_1601.pt');torch.save(adapt['joint_selected'].state_dict(),R/'joint_selected_1601.pt')
 print('done',seed,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,default=1601);args=p.parse_args();data=corpus();(R/'environment.json').write_text(json.dumps({'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'cpu':next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),'threads':torch.get_num_threads(),'threadpools':threadpool_info(),'clock':'uncontrolled'},indent=2,default=str));run(args.seed,data)
