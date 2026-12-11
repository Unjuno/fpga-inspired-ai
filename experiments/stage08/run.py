import base as b
import torch, numpy as np, math, time, itertools, copy, csv, json, pathlib, sys
from torch import nn
from torch.nn import functional as F
R=pathlib.Path(__file__).parent
D,N,T,B,V=b.D,b.N,b.T,b.B,b.V
H=4; W=D//H
SEEDS=[801,802,803]; STEPS=350; FT=80
PAIRS=[(0,1,2,3),(0,2,1,3),(0,3,1,2)]
CONFIGS=[c for c in itertools.product([1,2,4],repeat=N) if sum(c)==6]
class Shared(nn.Module):
 def __init__(self,old,g,perm):
  super().__init__();self.g=g;self.n1=copy.deepcopy(old.n1);self.n2=copy.deepcopy(old.n2);self.ff=copy.deepcopy(old.ff);self.qkv=nn.Linear(D,D+2*g*W);self.proj=copy.deepcopy(old.proj)
  ix=torch.tensor(perm);w=old.qkv.weight.detach().reshape(3,H,W,D)[:,ix];a=old.qkv.bias.detach().reshape(3,H,W)[:,ix]
  with torch.no_grad():
   self.qkv.weight.copy_(torch.cat([w[0].reshape(D,D),w[1].reshape(g,H//g,W,D).mean(1).reshape(g*W,D),w[2].reshape(g,H//g,W,D).mean(1).reshape(g*W,D)]));self.qkv.bias.copy_(torch.cat([a[0].reshape(D),a[1].reshape(g,H//g,W).mean(1).flatten(),a[2].reshape(g,H//g,W).mean(1).flatten()]));self.proj.weight.copy_(old.proj.weight.reshape(D,H,W)[:,ix].reshape(D,D))
 def attention(self,x,cache=None):
  bs,t,_=x.shape; q,k,v=self.qkv(self.n1(x)).split([D,self.g*W,self.g*W],-1);q=q.reshape(bs,t,H,W).transpose(1,2);k=k.reshape(bs,t,self.g,W).transpose(1,2);v=v.reshape(bs,t,self.g,W).transpose(1,2)
  if cache is not None:k=torch.cat([cache[0],k],2);v=torch.cat([cache[1],v],2)
  y=F.scaled_dot_product_attention(q,k,v,is_causal=cache is None,enable_gqa=self.g!=H);return self.proj(y.transpose(1,2).reshape(bs,t,D)),(k,v)
 def forward(self,x,cache=None,use_cache=False):
  a,kv=self.attention(x,cache);x=x+a;x=x+self.ff(self.n2(x));return x,kv if use_cache else None
@torch.no_grad()
def calibrate(m,bs):
 xs=[[] for _ in range(N)];hs=[]
 for i,bl in enumerate(m.blocks):
  def h(mod,args,i=i):xs[i].append(args[0].clone())
  hs.append(bl.register_forward_pre_hook(h))
 for x,_ in bs:m(x)
 for h in hs:h.remove()
 lib=[];stats=[]
 for i,old in enumerate(m.blocks):
  xx=torch.cat(xs[i]);yy=old(xx)[0];ops={4:copy.deepcopy(old)}
  for g in [1,2]:
   opts=[]
   for perm in PAIRS if g==2 else [PAIRS[0]]:
    a=Shared(old,g,perm);e=(a(xx)[0]-yy).square().mean().item();stats.append(dict(layer=i,g=g,perm=str(perm),mse=e));opts.append((e,a))
   ops[g]=min(opts,key=lambda t:t[0])[1]
  lib.append(ops)
 return lib,stats

def assign(m,lib,c):
 mm=copy.deepcopy(m)
 for i,g in enumerate(c):mm.blocks[i]=copy.deepcopy(lib[i][g])
 return mm

def config(c):return ''.join(map(str,c))
def cachebytes(cache):return sum(t.numel()*t.element_size() for pair in cache for t in pair)
@torch.no_grad()
def bench_all(models,xx,seed):
 rng=np.random.default_rng(seed);out={};cached={}
 for name,m in models.items():
  m.eval();prompt=xx[:1,:-1];token=xx[:1,-1:];_,kv=m(prompt,use_cache=True);z,nkv=m(token,kv,use_cache=True);err=(z[:,0]-m(xx[:1])[:,-1]).abs().max().item();assert err<2e-4,(name,err);out[name]=dict(cache_bytes=cachebytes(nkv),cache_error=err);cached[name]=(token,kv)
 for kind in ['prefill','decode']:
  def call(name):
   m=models[name];return m(xx) if kind=='prefill' else m(cached[name][0],cached[name][1],use_cache=True)
  for _ in range(5):
   for name in models:call(name)
  ar={n:[] for n in models}
  for _ in range(51):
   for n in rng.permutation(list(models)):
    t=time.perf_counter_ns();call(n);ar[n].append((time.perf_counter_ns()-t)/1e6)
  for n in models:
   for s,q in [('p10',.1),('p50',.5),('p90',.9)]:out[n][kind+'_'+s+'_ms']=float(np.quantile(ar[n],q))
 return out
@torch.no_grad()
def fused_check(m,xx):
 bl=m.blocks[0];x=bl.n1(m.emb(xx)+m.pos(torch.arange(xx.shape[1])));w=bl.qkv.weight;bi=bl.qkv.bias
 def fused():return bl.qkv(x)
 def split():return torch.cat([F.linear(x,w[i*D:(i+1)*D],bi[i*D:(i+1)*D]) for i in range(3)],-1)
 err=(fused()-split()).abs().max().item();assert err<1e-5
 arr=[[],[]];fs=[fused,split]
 for i in range(10):fused();split()
 for j in range(101):
  for i in (j%2,1-j%2):
   t=time.perf_counter_ns();fs[i]();arr[i].append((time.perf_counter_ns()-t)/1e6)
 return dict(qkv_maxdiff=err,fused_ms=float(np.median(arr[0])),split_ms=float(np.median(arr[1])))

def save(name,rows):
 with (R/name).open('w') as f:wr=csv.DictWriter(f,fieldnames=list(rows[0]));wr.writeheader();wr.writerows(rows)

def prune(q,k,v,page,eps):
 nr,t,d=k.shape;nb=t//page;assert t%page==0; k=k.reshape(nr,nb,page,d);v=v.reshape(nr,nb,page,d)
 lo=k.min(2);hi=k.max(2);ub=(np.where(q[:,None,:]>=0,hi,lo)*q[:,None,:]).sum(-1)/math.sqrt(d)
 order=np.argsort(-ub,axis=1,kind='stable');u=np.take_along_axis(ub,order,1);offset=u[:,0];upper=page*np.exp(u-offset[:,None]);suffix=np.concatenate([np.cumsum(upper[:,::-1],1)[:,::-1],np.zeros((nr,1))],1)
 den=np.zeros(nr);num=np.zeros((nr,d));used=np.zeros(nr,dtype=int);active=np.arange(nr)
 for j in range(nb):
  if not len(active):break
  idx=order[active,j];ks=k[active,idx];vs=v[active,idx];scores=np.einsum('rd,rpd->rp',q[active],ks)/math.sqrt(d);a=np.exp(scores-offset[active,None]);den[active]+=a.sum(1);num[active]+=np.einsum('rp,rpd->rd',a,vs);used[active]+=1
  tail=suffix[active,j+1];active=active[tail/(den[active]+tail)>eps]
 out=num/den[:,None];tail=suffix[np.arange(nr),used];cert=tail/(den+tail)
 raw=np.einsum('rd,rbpd->rbp',q,k)/math.sqrt(d);assert np.max(raw-ub[:,:,None])<1e-10
 wt=np.exp(raw-offset[:,None,None]);total=wt.sum((1,2));exact=np.einsum('rbp,rbpd->rd',wt,v)/total[:,None];om=1-den/total;err=np.linalg.norm(out-exact,axis=1);vmax=np.linalg.norm(v,axis=-1).max((1,2));bound=2*vmax*cert
 assert np.all(om<=cert+1e-10);assert np.all(err<=bound+1e-10);assert np.all(cert<=eps+1e-10)
 return out,dict(rows=nr,skip=int((nb-used).sum()*page),total=nr*t,bound_dots=nr*nb,cert_max=float(cert.max()),om_max=float(om.max()),err_max=float(err.max()),violation=int((err>bound+1e-10).sum()))
@torch.no_grad()
def test_prune(m,bs,page,eps):
 nll=0;correct=0;n=0;agree=0;ref_nll=0;counts=dict(rows=0,skip=0,total=0,bound_dots=0,cert_max=0.,om_max=0.,err_max=0.,violation=0)
 for x,y in bs:
  _,cache=m(x[:,:-1],use_cache=True);target=y[:,-1];token=x[:,-1:];ref,_=m(token,cache,use_cache=True);h=m.emb(token)+m.pos(torch.tensor([T-1]));nr=x.shape[0]*H
  for i,bl in enumerate(m.blocks):
   q,k,v=bl.qkv(bl.n1(h)).reshape(x.shape[0],1,3,H,W).permute(2,0,3,1,4).unbind(0);k=torch.cat([cache[i][0],k],2);v=torch.cat([cache[i][1],v],2)
   o,st=prune(q.reshape(nr,W).double().numpy(),k.reshape(nr,T,W).double().numpy(),v.reshape(nr,T,W).double().numpy(),page,eps)
   for key in counts:counts[key]=max(counts[key],st[key]) if key.endswith('_max') else counts[key]+st[key]
   a=torch.from_numpy(o).float().reshape(x.shape[0],H,1,W).transpose(1,2).reshape(x.shape[0],1,D);h=h+bl.proj(a);h=h+bl.ff(bl.n2(h))
  z=m.head(m.norm(h))[:,0];ref=ref[:,0];nll+=F.cross_entropy(z,target,reduction='sum').item();ref_nll+=F.cross_entropy(ref,target,reduction='sum').item();correct+=(z.argmax(-1)==target).sum().item();agree+=(z.argmax(-1)==ref.argmax(-1)).sum().item();n+=target.numel()
 return dict(page=page,eps=eps,queries=n,nll=nll/n,ref_nll=ref_nll/n,ppl=math.exp(nll/n),accuracy=correct/n,agreement=agree/n,**counts)

def main():
 data,info=b.corpus();rows=[];search=[];local=[];prunes=[];checks=[];begin=time.perf_counter()
 seeds=[int(sys.argv[1])] if len(sys.argv)>1 else SEEDS
 for seed in seeds:
  torch.manual_seed(seed);tr,va,te=[data[k] for k in ['train','val','test']];val=b.batches(va,seed+8000,12);test=b.batches(te,seed+9000,40);cal=b.batches(tr,seed+10000,8)
  m=b.LM();pre=b.train(m,tr,STEPS,seed+1000,.003);t0=time.perf_counter();lib,ss=calibrate(m,cal);local.extend(dict(seed=seed,**s) for s in ss)
  for c in CONFIGS:search.append(dict(seed=seed,choice=config(c),val_nll=b.evaluate(assign(m,lib,c),val)[0]))
  best=min((r for r in search if r['seed']==seed),key=lambda r:r['val_nll'])['choice'];sc=time.perf_counter()-t0;print('seed',seed,'base seconds',round(pre,2),'choice',best,'search',round(sc,2),flush=True)
  models={};cfgs={'MHA':(4,4,4),'GQA':(2,2,2),'MQA':(1,1,1),'mapped':tuple(map(int,best))};initial={};trainsec={}
  for name,c in cfgs.items():
   mm=assign(m,lib,c);initial[name]=b.evaluate(mm,val)[0];trainsec[name]=b.train(mm,tr,FT,seed+2000,.001);models[name]=mm
  tim=bench_all(models,test[0][0],seed)
  for name,mm in models.items():
   nll,acc,num=b.evaluate(mm,test);c=cfgs[name];rows.append(dict(seed=seed,name=name,choice=config(c),params=sum(p.numel() for p in mm.parameters()),qkv_mac=sum(D*(D+2*g*W) for g in c),kv_heads=sum(c),pre_sec=pre,search_sec=sc,ft_sec=trainsec[name],initial_val_nll=initial[name],test_nll=nll,test_ppl=math.exp(nll),test_acc=acc,test_tokens=num,**tim[name]));print(name,config(c),'ppl',round(math.exp(nll),3),'decode ms',round(tim[name]['decode_p50_ms'],3),flush=True)
  dense=models['MHA'];checks.append(dict(seed=seed,**fused_check(dense,test[0][0])))
  for page in [2,4,8]:
   for eps in [.01,.05,.1]:prunes.append(dict(seed=seed,**test_prune(dense,test,page,eps)))
  print('pruning done',seed,[(r['page'],r['eps'],round(r['skip']/r['total'],3)) for r in prunes if r['seed']==seed],flush=True)
  for name,x in [('raw',rows),('search',search),('calibration',local),('prune',prunes),('checks',checks)]:save(name+'_'+str(seed)+'.csv',x)
  torch.save({'seed':seed,'state_dict':dense.state_dict()},R/f'dense_{seed}.pt')
 env=dict(seconds=time.perf_counter()-begin,torch=torch.__version__,numpy=np.__version__,python=sys.version,cpu=next(s.split(':',1)[1].strip() for s in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),threads=torch.get_num_threads(),threadpools=b.threadpool_info(),seeds=seeds,configs=CONFIGS,corpus=info)
 (R/f'environment_{seeds[0]}.json').write_text(json.dumps(env,indent=2));print('DONE',env['seconds'],flush=True)
if __name__=='__main__':main()
