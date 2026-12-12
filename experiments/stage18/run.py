import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import ast,sysconfig,pathlib,hashlib,re,math,time,copy,csv,json,random,platform,argparse,itertools
from collections import Counter
import torch,numpy as np
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits,threadpool_info
threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
R=pathlib.Path(__file__).resolve().parent
D,H,G,L,M,V=96,4,2,3,192,2048;DH=D//H

def corpus():
 root=pathlib.Path(sysconfig.get_path('stdlib'));groups={};seen=set();dup=0
 for p in sorted(root.rglob('*.py')):
  parts=p.relative_to(root).parts
  if len(parts)>4 or any(x in ('site-packages','dist-packages','test','tests','__pycache__','idlelib','tkinter','turtledemo','ensurepip','venv') for x in parts):continue
  try:a=ast.parse(p.read_text(encoding='utf8'))
  except (SyntaxError,UnicodeError,OSError):continue
  docs=[]
  for n in ast.walk(a):
   if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
    s=ast.get_docstring(n,clean=True)
    if s and len(s)>=60:
     s=s.encode('ascii','replace').decode();h=hashlib.sha256(s.encode()).hexdigest()
     if h in seen:dup+=1;continue
     seen.add(h);docs.append(s)
  if docs:groups.setdefault(parts[0] if len(parts)>1 else p.stem,[]).extend(docs)
 split={k:[] for k in ('train','val','test')};names={k:[] for k in split}
 for g,ds in sorted(groups.items()):
  h=int(hashlib.sha256(g.encode()).hexdigest()[:8],16)%10;k='train' if h<8 else ('val' if h==8 else 'test');split[k].extend(ds);names[k].append(g)
 texts={k:'\n\n'.join(v) for k,v in split.items()};pat=r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]';counts=Counter(s for s in re.findall(pat,texts['train']) if len(s)>1)
 vocab={s:i+128 for i,(s,_) in enumerate(sorted(counts.items(),key=lambda t:(-t[1],t[0]))[:V-128])}
 data={k:torch.tensor([a for s in re.findall(pat,v) for a in ([vocab[s]] if s in vocab else [ord(c) for c in s])],dtype=torch.long) for k,v in texts.items()}
 info={k:{'tokens':len(data[k]),'sha256':hashlib.sha256(texts[k].encode()).hexdigest(),'groups':names[k]} for k in data};info['dedup']=dup
 return data,info,vocab

def batches(x,seed,n,B=4,T=64):
 g=torch.Generator().manual_seed(seed);starts=torch.randint(0,len(x)-T,(n,B),generator=g);a=x[starts[:,:,None]+torch.arange(T+1)];return [(z[:,:-1],z[:,1:]) for z in a]
def lin(w):
 l=nn.Linear(w.shape[1],w.shape[0],bias=False);l.weight.data.copy_(w);return l
class Norm(nn.Module):
 def __init__(self):super().__init__();self.g=nn.Parameter(torch.ones(D));self.fold=False
 def forward(self,x):
  z=x*torch.rsqrt(x.square().mean(-1,keepdim=True)+1e-5);return z if self.fold else z*self.g
class Att(nn.Module):
 def __init__(self):
  super().__init__();self.r=DH;self.q=nn.Linear(D,H*DH,bias=False);self.k=nn.Linear(D,G*DH,bias=False);self.v=nn.Linear(D,G*DH,bias=False);self.o=nn.Linear(H*DH,D,bias=False);self.pack=None;self.route='repeat'
  freq=10000.**(-2*torch.arange(DH//2).float()/DH);a=torch.arange(2048).float()[:,None]*freq[None,:];self.register_buffer('cis',torch.polar(torch.ones_like(a),a),persistent=False)
 def project(self,x,offset):
  b,t,_=x.shape;q,k,v=(self.q(x),self.k(x),self.v(x)) if self.pack is None else self.pack(x).split([H*DH,G*DH,G*self.r],-1)
  q=q.reshape(b,t,H,DH).transpose(1,2);k=k.reshape(b,t,G,DH).transpose(1,2);v=v.reshape(b,t,G,self.r).transpose(1,2)
  def rot(z):return torch.view_as_real(torch.view_as_complex(z.unflatten(-1,(-1,2)))*self.cis[offset:offset+t][None,None]).flatten(-2)
  return rot(q),rot(k),v
 def aggregates(self,x,cache=None,offset=0):
  b,t,_=x.shape;q,k,v=self.project(x,offset)
  if cache is not None:
   kc,vc=cache;kc[:,:,offset:offset+t].copy_(k);vc[:,:,offset:offset+t].copy_(v);k=kc[:,:,:offset+t];v=vc[:,:,:offset+t]
  mask=(torch.arange(offset+t)[None,:]<=torch.arange(offset,offset+t)[:,None]) if t>1 and offset>0 else None
  if self.route=='group' and t==1:
   qg=q.reshape(b,G,H//G,DH);a=((qg@k.transpose(-1,-2))*DH**-.5).softmax(-1)@v;a=a.reshape(b,H,1,self.r)
  elif self.route in ('native','group'):
   a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=t>1 and offset==0,scale=DH**-.5,enable_gqa=True)
  else:
   a=F.scaled_dot_product_attention(q,k.repeat_interleave(H//G,1),v.repeat_interleave(H//G,1),attn_mask=mask,is_causal=t>1 and offset==0,scale=DH**-.5)
  return a.transpose(1,2)
 def forward(self,x,cache=None,offset=0):return self.o(self.aggregates(x,cache,offset).flatten(-2))
class FF(nn.Module):
 def __init__(self):super().__init__();self.gate=nn.Linear(D,M,bias=False);self.up=nn.Linear(D,M,bias=False);self.down=nn.Linear(M,D,bias=False);self.pack=None
 def forward(self,x):
  a,b=(self.gate(x),self.up(x)) if self.pack is None else self.pack(x).split(M,-1);return self.down(F.silu(a)*b)
class Block(nn.Module):
 def __init__(self):super().__init__();self.n1=Norm();self.att=Att();self.n2=Norm();self.ff=FF()
 def forward(self,x,cache=None,offset=0):
  x=x+self.att(self.n1(x),cache,offset);return x+self.ff(self.n2(x))
class LM(nn.Module):
 def __init__(self):super().__init__();self.emb=nn.Embedding(V,D);self.blocks=nn.ModuleList([Block() for _ in range(L)]);self.norm=Norm();self.apply(self.init)
 @staticmethod
 def init(m):
  if isinstance(m,(nn.Linear,nn.Embedding)):nn.init.normal_(m.weight,std=.02)
 def forward(self,x,caches=None,offset=0,last=False):
  z=self.emb(x)
  for i,b in enumerate(self.blocks):z=b(z,None if caches is None else caches[i],offset)
  return F.linear(self.norm(z[:,-1:] if last else z),self.emb.weight)
 def caches(self,b,t):return [(torch.empty(b,G,t,DH),torch.empty(b,G,t,z.att.r)) for z in self.blocks]
def train(m,bs):
 opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);m.train();s=time.perf_counter()
 for i,(x,y) in enumerate(bs):
  opt.param_groups[0]['lr']=.002*(1-.5*i/len(bs));opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x).flatten(0,1),y.flatten());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
 return time.perf_counter()-s
@torch.no_grad()
def evaluate(m,bs):
 m.eval();nll=0.;n=0
 for x,y in bs:
  z=m(x);nll+=float(F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='sum'));n+=y.numel()
 return nll/n
@torch.no_grad()
def calibrate(m,bs):
 xs=[[] for _ in m.blocks];hooks=[]
 for i,b in enumerate(m.blocks):hooks.append(b.att.register_forward_pre_hook(lambda mod,args,i=i:xs[i].append(args[0].detach())))
 m.eval()
 for x,_ in bs:m(x)
 for h in hooks:h.remove()
 out=[]
 for b,xs_i in zip(m.blocks,xs):
  a=b.att;vs=[];zs=[]
  for x in xs_i:vs.append(a.v(x).reshape(-1,G,DH));zs.append(a.aggregates(x).reshape(-1,H,DH))
  out.append((torch.cat(vs).double(),torch.cat(zs).double()))
 return out
@torch.no_grad()
def map_att(a,cal,r,method):
 v,z=cal;w=a.o.weight.double().reshape(D,H,DH);vw=a.v.weight.double().reshape(G,DH,D);enc=[];dec=[];surrogate=[]
 for j in range(G):
  hs=slice(j*(H//G),(j+1)*(H//G));zp=z[:,hs,:].reshape(-1,DH);wp=w[:,hs,:].reshape(-1,DH)
  if method in ('pca','att_pca'):
   _,_,vh=torch.linalg.svd(v[:,j] if method=='pca' else zp,full_matrices=False);e=vh[:r].T;d=e.T
  else:
   metric=wp.T@wp;ev,u=torch.linalg.eigh(metric);floor=max(float(ev.max())*1e-10,1e-12);root=(u*ev.clamp_min(floor).sqrt())@u.T;inv=(u*ev.clamp_min(floor).rsqrt())@u.T
   _,_,vh=torch.linalg.svd(zp@root,full_matrices=False);basis=vh[:r].T;e=root@basis;d=basis.T@inv
  enc.append(e);dec.append(d);surrogate.append(float(((zp-zp@e@d)@wp.T).square().mean()))
 enc_v=torch.cat([e.T@vw[j] for j,e in enumerate(enc)],0);folded=torch.cat([w[:,j]@dec[j//(H//G)].T for j in range(H)],1)
 zz=torch.cat([z[:,j]@enc[j//(H//G)] for j in range(H)],1);target=z.flatten(1)@a.o.weight.double().T
 if method=='obs_refit':
  prior=folded.T;gram=zz.T@zz;ridge=1e-4*float(gram.diag().mean())+1e-12;folded=torch.linalg.solve(gram+ridge*torch.eye(H*r,dtype=torch.float64),zz.T@target+ridge*prior).T
 pred=zz@folded.T;b=copy.deepcopy(a);b.r=r;b.v=lin(enc_v.float());b.o=lin(folded.float());return b,float((pred-target).square().mean()),sum(surrogate)/G
@torch.no_grad()
def combine(m,atts):
 b=copy.deepcopy(m)
 for i,a in atts.items():b.blocks[i].att=copy.deepcopy(a)
 return b
@torch.no_grad()
def packed(m,route):
 z=copy.deepcopy(m)
 for b in z.blocks:
  a=b.att;g=b.n1.g.detach();a.pack=lin(torch.cat([a.q.weight*g,a.k.weight*g,a.v.weight*g]));a.q=a.k=a.v=None;b.n1.fold=True;a.route=route
  f=b.ff;g=b.n2.g.detach();f.pack=lin(torch.cat([f.gate.weight*g,f.up.weight*g]));f.gate=f.up=None;b.n2.fold=True
 return z.eval()
def write_csv(name,rows):
 with (R/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@torch.no_grad()
def audit(m,p,x,seed,mode):
 a=m(x);b=p(x);cc=p.caches(len(x),x.shape[1]);p(x[:,:-1],cc);c=p(x[:,-1:],cc,x.shape[1]-1);xx=x.clone();xx[:,32:]=torch.randint(V,xx[:,32:].shape);ca=(p(xx)[:,:32]-b[:,:32]).abs().max().item();er=(a-b).abs().max().item();ce=(c-b[:,-1:]).abs().max().item();mis=(a.argmax(-1)!=b.argmax(-1)).sum().item();return dict(seed=seed,mode=mode,logit=er,cache=ce,causal=ca,argmax=mis,pass_tol=int(max(er,ce,ca)<1e-4))
@torch.no_grad()
def bench(models,seed):
 rows=[];rng=random.Random(seed);g=torch.Generator().manual_seed(seed+777)
 for B,T in [(1,64),(4,64),(4,1024)]:
  x=torch.randint(V,(B,T+1),generator=g);c={n:m.caches(B,T+1) for n,m in models.items()}
  for n,m in models.items():m(x[:,:T],c[n],last=True)
  for _ in range(4):
   for n,m in models.items():m(x[:,T:],c[n],T,last=True)
  for rep in range(25):
   names=list(models);rng.shuffle(names)
   for n in names:
    t=time.perf_counter_ns();models[n](x[:,T:],c[n],T,last=True);ms=(time.perf_counter_ns()-t)/1e6;rows.append(dict(seed=seed,mode=n,B=B,T=T,rep=rep,ms=ms,cache_bytes=sum(a.numel()*a.element_size()+b.numel()*b.element_size() for a,b in c[n])))
 return rows

def run(seed,data,steps):
 torch.manual_seed(seed);m=LM();tr=batches(data['train'],seed+10000,steps);cb=batches(data['train'],18200,8);val=batches(data['val'],18300,12);test=batches(data['test'],18400,24)
 train_s=train(m,tr);s=time.perf_counter();cal=calibrate(m,cb);cal_s=time.perf_counter()-s;base_val=evaluate(m,val);base_test=evaluate(m,test)
 print('trained',seed,round(train_s,3),round(base_test,5),flush=True);local={};lr=[];pr=[];start=time.perf_counter()
 for i,b in enumerate(m.blocks):
  for r in [4,8,12,16,20,24]:
   t=time.perf_counter();a,err,surr=map_att(b.att,cal[i],r,'obs_refit');build_s=time.perf_counter()-t;local[i,r]=a;t=time.perf_counter();nv=evaluate(combine(m,{i:a}),val);eval_s=time.perf_counter()-t;lr.append(dict(seed=seed,layer=i,rank=r,val_nll=nv,delta=nv-base_val,local_mse=err,surrogate_mse=surr,build_s=build_s,eval_s=eval_s))
 choices=[p for p in itertools.product([4,8,12,16,20,24],repeat=L) if sum(p)==36];scores={(r['layer'],r['rank']):r['delta'] for r in lr};rank=min(choices,key=lambda p:sum(scores[i,r] for i,r in enumerate(p)))
 models={'dense':m,'alloc_refit':combine(m,{i:local[i,r] for i,r in enumerate(rank)})};costs={'dense':0.,'alloc_refit':time.perf_counter()-start}
 for r in [12,6]:
  for method in (['pca','att_pca','obs','obs_refit'] if r==12 else ['pca','obs','obs_refit']):
   start=time.perf_counter();aa={}
   for i,b in enumerate(m.blocks):
    a,err,surr=map_att(b.att,cal[i],r,method);aa[i]=a;pr.append(dict(seed=seed,layer=i,rank=r,method=method,local_mse=err,surrogate_mse=surr))
   name=f'{method}_{r}';models[name]=combine(m,aa);costs[name]=time.perf_counter()-start
 rows=[];aud=[];bm={};x=test[0][0]
 for name,z in models.items():
  ranks=[b.att.r for b in z.blocks];tn=evaluate(z,test);vn=evaluate(z,val);cache=sum(G*(DH+r) for r in ranks);params=sum(p.numel() for p in z.parameters());mac=3*D*M*L+sum(D*(H*DH+G*DH+G*r+H*r) for r in ranks)
  rows.append(dict(seed=seed,mode=name,ranks='-'.join(map(str,ranks)),params=params,block_mac=mac,cache_elements=cache,val_nll=vn,test_nll=tn,delta_nll=tn-base_test,ppl=math.exp(tn),map_s=costs[name],cal_s=cal_s,train_s=train_s))
  for route in ['native','group']:
   p=packed(z,route);aud.append(audit(z,p,x,seed,name+'_'+route))
   if name in ('dense','pca_12','obs_refit_12','alloc_refit'):bm[name+'_'+route]=p
 full=combine(m,{i:local[i,24] for i in range(L)});aud.append(audit(m,packed(full,'native'),x,seed,'full_rank_refit'));assert all(a['pass_tol'] for a in aud),aud
 write_csv(f'quality_{seed}.csv',rows);write_csv(f'local_{seed}.csv',lr);write_csv(f'proxy_{seed}.csv',pr);write_csv(f'audit_{seed}.csv',aud);print('quality',seed,[(r['mode'],round(r['delta_nll'],6),r['ranks']) for r in rows],flush=True)
 write_csv(f'timing_{seed}.csv',bench(bm,seed));print('done',seed,flush=True)
 if seed==1801:torch.save(m.state_dict(),R/'dense_1801.pt');torch.save(models['obs_refit_12'].state_dict(),R/'obs_refit_12_1801.pt')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);p.add_argument('--steps',type=int,default=280);args=p.parse_args();env={'python':platform.python_version(),'torch':torch.__version__,'numpy':np.__version__,'cpu':next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),'threads':torch.get_num_threads(),'clock':'uncontrolled','affinity':sorted(os.sched_getaffinity(0)),'threadpools':threadpool_info(),'steps':args.steps,'dtype':'float32 (calibration decomposition float64)'};(R/f'env_{args.seed}.json').write_text(json.dumps(env,indent=2,default=str));data,info,vocab=corpus();(R/f'manifest_{args.seed}.json').write_text(json.dumps(info,indent=2));
 if args.seed==1801:(R/'vocab.json').write_text(json.dumps(vocab,sort_keys=True))
 run(args.seed,data,args.steps)
