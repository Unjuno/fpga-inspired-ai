import os
for k in ['OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS']:os.environ[k]='1'
import ast,pathlib,sysconfig,hashlib,json,time,math,itertools,copy,csv,sys,platform
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits,threadpool_info
threadpool_limits(1);torch.set_num_threads(1);torch.set_num_interop_threads(1)
ROOT=pathlib.Path(__file__).parent
D,H,N,T,B,V=48,96,3,48,8,128
STEPS,FT=350,80; SEEDS=[701,702,703]
COST={'F':2*D*H,'M':2*D*48,'S':2*D*24,'L':2*D*12}; BUDGET=COST['F']*N//2

def corpus():
 base=pathlib.Path(sysconfig.get_path('stdlib')); groups={};manifest=[]
 for p in sorted(base.rglob('*.py')):
  r=p.relative_to(base);parts=r.parts
  if len(parts)>4 or any(x in ('site-packages','dist-packages','test','tests','__pycache__','idlelib','tkinter','turtledemo','ensurepip','venv') for x in parts):continue
  try:tree=ast.parse(p.read_text(encoding='utf8'))
  except (SyntaxError,UnicodeError,OSError):continue
  docs=[]
  for n in ast.walk(tree):
   if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
    s=ast.get_docstring(n,clean=True)
    if s and len(s)>=60:docs.append(s.encode('ascii','replace').decode())
  if docs:
   s='\n\n'.join(docs)+'\n\n'; group=parts[0] if len(parts)>1 else p.stem;groups.setdefault(group,[]).append(s);manifest.append(dict(file=str(r),group=group,chars=len(s),sha256=hashlib.sha256(s.encode()).hexdigest()))
 split={k:[] for k in ('train','val','test')};names={k:[] for k in split}
 for g,docs in sorted(groups.items()):
  h=int(hashlib.sha256(g.encode()).hexdigest()[:8],16)%10;k='train' if h<8 else ('val' if h==8 else 'test');split[k].extend(docs);names[k].append(g)
 data={k:torch.tensor(list(''.join(v).encode('ascii')),dtype=torch.long) for k,v in split.items()};info={k:dict(chars=len(v),groups=names[k],sha256=hashlib.sha256(bytes(v.tolist())).hexdigest()) for k,v in data.items()}
 (ROOT/'corpus_manifest.json').write_text(json.dumps(dict(splits=info,files=manifest),indent=2));return data,info

def batch(data,g):
 s=torch.randint(0,len(data)-T,(B,),generator=g);a=data[s[:,None]+torch.arange(T+1)];return a[:,:-1],a[:,1:]
def batches(data,seed,n):
 g=torch.Generator().manual_seed(seed);return [batch(data,g) for _ in range(n)]
class FF(nn.Module):
 def __init__(self,h=H,pwl=False):
  super().__init__();self.up=nn.Linear(D,h);self.down=nn.Linear(h,D);self.pwl=pwl
  if pwl:self.register_buffer('lut',F.gelu(torch.linspace(-8,8,65)))
 def act(self,z):
  if not self.pwl:return F.gelu(z)
  u=((z+8)*4).clamp(0,64);i=u.floor().long().clamp(max=63);f=u-i;a=self.lut[i]+f*(self.lut[i+1]-self.lut[i]);return torch.where(z>8,z,torch.where(z<-8,0.,a))
 def forward(self,x):return self.down(self.act(self.up(x)))
class Aff(nn.Module):
 def __init__(self):super().__init__();self.a=nn.Linear(D,D//4,bias=False);self.b=nn.Linear(D//4,D)
 def forward(self,x):return self.b(self.a(x))
class Block(nn.Module):
 def __init__(self):
  super().__init__();self.n1=nn.LayerNorm(D);self.n2=nn.LayerNorm(D);self.qkv=nn.Linear(D,3*D);self.proj=nn.Linear(D,D);self.ff=FF(2*D)
 def forward(self,x,cache=None,use_cache=False):
  b,t,d=x.shape;q,k,v=self.qkv(self.n1(x)).reshape(b,t,3,4,D//4).permute(2,0,3,1,4).unbind(0)
  if cache is not None:k=torch.cat((cache[0],k),2);v=torch.cat((cache[1],v),2)
  a=F.scaled_dot_product_attention(q,k,v,is_causal=cache is None).transpose(1,2).reshape(b,t,d);x=x+self.proj(a);x=x+self.ff(self.n2(x));return x,(k,v) if use_cache else None
class LM(nn.Module):
 def __init__(self):
  super().__init__();self.emb=nn.Embedding(V,D);self.pos=nn.Embedding(T,D);self.blocks=nn.ModuleList([Block() for _ in range(N)]);self.norm=nn.LayerNorm(D);self.head=nn.Linear(D,V,bias=False);self.head.weight=self.emb.weight
 def forward(self,x,cache=None,use_cache=False):
  off=0 if cache is None else cache[0][0].shape[2];h=self.emb(x)+self.pos(torch.arange(off,off+x.shape[1]));cs=[]
  for i,bl in enumerate(self.blocks):h,c=bl(h,None if cache is None else cache[i],use_cache);cs.append(c)
  z=self.head(self.norm(h));return (z,cs) if use_cache else z

def train(m,data,steps,seed,lr):
 m.train();g=torch.Generator().manual_seed(seed);opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01);ts=time.perf_counter()
 for s in range(steps):
  x,y=batch(data,g);loss=F.cross_entropy(m(x).reshape(-1,V),y.flatten());opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
 return time.perf_counter()-ts
@torch.no_grad()
def evaluate(m,bs):
 m.eval();tot=correct=n=0
 for x,y in bs:
  z=m(x);tot+=F.cross_entropy(z.reshape(-1,V),y.flatten(),reduction='sum').item();correct+=(z.argmax(-1)==y).sum().item();n+=y.numel()
 return tot/n,correct/n,n
@torch.no_grad()
def calibrate(m,bs):
 m.eval();xs=[[] for _ in range(N)];hooks=[]
 for i,bl in enumerate(m.blocks):
  def hook(mod,args,i=i):xs[i].append(args[0].reshape(-1,D).clone())
  hooks.append(bl.ff.register_forward_pre_hook(hook))
 for x,_ in bs:m(x)
 for h in hooks:h.remove()
 lib=[];stats=[]
 for i,bl in enumerate(m.blocks):
  x=torch.cat(xs[i]);old=bl.ff;y=old(x);a=old.act(old.up(x));order=(a.square().mean(0).sqrt()*old.down.weight.norm(dim=0)).argsort(descending=True)
  xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym;w=torch.linalg.solve(xc.T@xc+torch.eye(D)*.01,xc.T@yc).T;u,s,vh=torch.linalg.svd(w,full_matrices=False);aff=Aff();aff.a.weight.copy_(vh[:12]);aff.b.weight.copy_(u[:,:12]*s[:12]);aff.b.bias.copy_(ym-aff.b.weight@(aff.a.weight@xm));options={'F':copy.deepcopy(old),'L':aff}
  for key,h in [('M',48),('S',24)]:
   ix=order[:h];sm=FF(h);sm.up.weight.copy_(old.up.weight[ix]);sm.up.bias.copy_(old.up.bias[ix]);sm.down.weight.copy_(old.down.weight[:,ix]);sm.down.bias.copy_(old.down.bias);sm.down.bias.add_((y-sm(x)).mean(0));options[key]=sm
  for key,mod in options.items():stats.append(dict(layer=i,op=key,mse=float((mod(x)-y).square().mean())))
  lib.append(options)
 return lib,stats

def assign(m,lib,choice):
 mm=copy.deepcopy(m)
 for i,c in enumerate(choice):mm.blocks[i].ff=copy.deepcopy(lib[i][c])
 return mm

def scratch(choice):
 m=LM()
 for i,c in enumerate(choice):m.blocks[i].ff=Aff() if c=='L' else FF({'F':96,'M':48,'S':24}[c])
 return m

def to_pwl(m):
 mm=copy.deepcopy(m)
 for b in mm.blocks:
  if isinstance(b.ff,FF):
   o=b.ff;n=FF(o.up.out_features,True);n.up.load_state_dict(o.up.state_dict());n.down.load_state_dict(o.down.state_dict());b.ff=n
 return mm
@torch.no_grad()
def bench(m,x):
 m.eval();prompt=x[:1,:T-1];token=x[:1,T-1:];full=m(x[:1]);_,cache=m(prompt,use_cache=True);z,_=m(token,cache,use_cache=True);err=(z[:,0]-full[:,-1]).abs().max().item();assert err<2e-4,err
 out=dict(cache_max_abs_error=err)
 for name,fn in [('prefill',lambda:m(x)),('decode',lambda:m(token,cache,use_cache=True))]:
  for _ in range(5):fn()
  arr=[]
  for _ in range(31):
   t=time.perf_counter_ns();fn();arr.append((time.perf_counter_ns()-t)/1e6)
  for suff,q in [('ms',.5),('p10_ms',.1),('p90_ms',.9)]:out[name+'_'+suff]=float(np.quantile(arr,q))
 return out

def save(name,rows):
 with (ROOT/name).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 start=time.perf_counter();data,info=corpus();print('corpus',[(k,v['chars'],len(v['groups'])) for k,v in info.items()],flush=True);rows=[];search=[];local=[]
 selected=[int(sys.argv[1])] if len(sys.argv)>1 else SEEDS
 for seed in selected:
  torch.manual_seed(seed);tr,va,te=(data[k] for k in ['train','val','test']);val=batches(va,seed+8000,16);test=batches(te,seed+9000,40);cal=batches(tr,seed+10000,12)
  m=LM();base=train(m,tr,STEPS,seed+1000,.003);print('trained',seed,base,flush=True);t0=time.perf_counter();lib,stats=calibrate(m,cal);local.extend(dict(seed=seed,**s) for s in stats)
  for c in itertools.product(COST,repeat=N):
   cost=sum(COST[x] for x in c)
   if cost<=BUDGET:search.append(dict(seed=seed,choice=''.join(c),mac=cost,val_nll=evaluate(assign(m,lib,c),val)[0]))
  eligible=[x for x in search if x['seed']==seed];chosen=min(eligible,key=lambda z:(z['val_nll'],z['mac'],z['choice']))['choice'];mapsec=time.perf_counter()-t0;print('chosen',seed,chosen,'count',len(eligible),'search sec',mapsec,flush=True)
  def rec(name,mm,c,sec,steps):
   v=evaluate(mm,val);t=evaluate(mm,test);tim=bench(mm,test[0][0]);r=dict(seed=seed,name=name,choice=c,ff_mac=sum(COST[x] for x in c),params=sum(p.numel() for p in mm.parameters()),incremental_train_sec=sec,incremental_steps=steps,search_sec=mapsec,val_nll=v[0],test_nll=t[0],test_ppl=math.exp(t[0]),test_acc=t[1],test_tokens=t[2],**tim);rows.append(r);print('result',name,c,round(t[0],4),round(tim['decode_ms'],3),flush=True)
  rec('dense350',m,'FFF',base,STEPS);uni=assign(m,lib,'MMM');mapped=assign(m,lib,chosen);rec('uniform_map0',uni,'MMM',0,0);rec('hetero_map0',mapped,chosen,0,0)
  dense=copy.deepcopy(m);sec=train(dense,tr,FT,seed+2000,.001);rec('dense430',dense,'FFF',sec,FT)
  sec=train(uni,tr,FT,seed+2000,.001);rec('uniform_map_ft',uni,'MMM',sec,FT)
  sec=train(mapped,tr,FT,seed+2000,.001);rec('hetero_map_ft',mapped,chosen,sec,FT);rec('hetero_pwl_ft',to_pwl(mapped),chosen,0,0)
  for name,c in [('uniform_scratch','MMM'),('hetero_scratch',chosen)]:
   torch.manual_seed(seed);sm=scratch(c);sec=train(sm,tr,STEPS,seed+1000,.003)+train(sm,tr,FT,seed+2000,.001);rec(name,sm,c,sec,STEPS+FT)
  save(f'raw_{seed}.csv',rows);save(f'search_{seed}.csv',search);save(f'calibration_{seed}.csv',local)
 env=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,platform=platform.platform(),cpu=next(s.split(':',1)[1].strip() for s in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),torch_threads=torch.get_num_threads(),threadpools=threadpool_info(),seconds=time.perf_counter()-start,config=dict(D=D,H=H,layers=N,heads=4,T=T,B=B,V=V,steps=STEPS,ft=FT,seeds=selected,budget=BUDGET),corpus=info)
 (ROOT/f'environment_{selected[0]}.json').write_text(json.dumps(env,indent=2));print('DONE',env['seconds'],flush=True)
if __name__=='__main__':main()
