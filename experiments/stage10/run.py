import base as b
import torch, numpy as np, math, time, copy, csv, json, pathlib, sys, random
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_info
R=pathlib.Path(__file__).parent
D,H,N,T,B,V=b.D,b.H,b.N,b.T,b.B,b.V
STEPS=120
MODES=['dense','static48','flat_frozen','flat_learned','shared_learned','skip_learned']
# Criteria set before execution: NLL gap <= .05; FFN+router MAC <= .55 of dense;
# additionally both prefill and decode latency <= .95 of dense.
class RouteFF(nn.Module):
 def __init__(self,old,order,mode,seed):
  super().__init__();self.mode=mode;self.sparse=True;self.override=False;self.last=None;self.aux=None
  self.shared=24 if mode=='shared_learned' else 0
  self.nexp=3 if self.shared else 2
  self.width=24 if self.shared else (96 if mode=='skip_learned' else 48)
  if self.shared:order=torch.cat([order[:24],order[24:].reshape(24,3).T.reshape(-1)])
  elif mode.startswith('flat'):order=order.reshape(48,2).T.reshape(-1)
  else:order=torch.arange(H)
  self.up=nn.Linear(D,H);self.down=nn.Linear(H,D);self.router=nn.Linear(D,self.nexp)
  g=torch.Generator().manual_seed(seed)
  with torch.no_grad():
   self.up.weight.copy_(old.up.weight[order]);self.up.bias.copy_(old.up.bias[order]);self.down.weight.copy_(old.down.weight[:,order]);self.down.bias.copy_(old.down.bias);self.router.weight.copy_(torch.randn(self.router.weight.shape,generator=g)*.03);self.router.bias.zero_()
  if mode=='flat_frozen':self.router.requires_grad_(False)
  self.register_buffer('threshold',torch.tensor(0.));self.capture=False;self.captured=[]
 def forward(self,x):
  shape=x.shape;z=x.reshape(-1,D);logits=self.router(z)
  if self.mode=='skip_learned':logits=logits-torch.stack((torch.zeros_like(self.threshold),self.threshold))
  if self.capture:self.captured.append((logits[:,1]-logits[:,0]+self.threshold).detach())
  idx=logits.argmax(-1)
  if self.override:idx=(idx+1)%self.nexp
  self.last=idx.detach()
  if self.training or not self.sparse:
   hard=F.one_hot(idx,self.nexp).to(z.dtype)
   if self.training:
    p=logits.softmax(-1);mask=hard+(p-p.detach());self.aux=(mask.mean(0)-1/self.nexp).square().sum()
   else:mask=hard;self.aux=None
   h=F.gelu(self.up(z));out=self.down.bias.expand(len(z),D)
   if self.mode=='skip_learned':out=out+F.linear(h,self.down.weight)*mask[:,1,None]
   else:
    if self.shared:out=out+F.linear(h[:,:self.shared],self.down.weight[:,:self.shared])
    for j in range(self.nexp):
     a=self.shared+j*self.width;e=a+self.width;out=out+F.linear(h[:,a:e],self.down.weight[:,a:e])*mask[:,j,None]
   return out.reshape(shape)
  out=self.down.bias.expand(len(z),D).clone()
  if self.shared:out=out+F.linear(F.gelu(F.linear(z,self.up.weight[:self.shared],self.up.bias[:self.shared])),self.down.weight[:,:self.shared])
  if len(z)==1:
   j=int(idx.item())
   if self.mode=='skip_learned' and j==0:return out.reshape(shape)
   a=0 if self.mode=='skip_learned' else self.shared+j*self.width;e=a+self.width
   return (out+F.linear(F.gelu(F.linear(z,self.up.weight[a:e],self.up.bias[a:e])),self.down.weight[:,a:e])).reshape(shape)
  for j in range(self.nexp):
   if self.mode=='skip_learned' and j==0:continue
   ix=(idx==j).nonzero(as_tuple=True)[0]
   if not len(ix):continue
   a=0 if self.mode=='skip_learned' else self.shared+j*self.width;e=a+self.width
   sub=F.linear(F.gelu(F.linear(z.index_select(0,ix),self.up.weight[a:e],self.up.bias[a:e])),self.down.weight[:,a:e]);out.index_add_(0,ix,sub)
  return out.reshape(shape)
 def mac(self):return 2*D*(H*(self.last==1).float().mean().item() if self.mode=='skip_learned' else self.shared+self.width)+D*self.nexp
@torch.no_grad()
def orders(m,bs):
 xs=[[] for _ in range(N)];hooks=[]
 for i,bl in enumerate(m.blocks):hooks.append(bl.ff.register_forward_pre_hook(lambda mod,args,i=i:xs[i].append(args[0].reshape(-1,D).clone())))
 for x,y in bs:m(x)
 for h in hooks:h.remove()
 return [(F.gelu(bl.ff.up(torch.cat(xs[i]))).square().mean(0).sqrt()*bl.ff.down.weight.norm(dim=0)).argsort(descending=True) for i,bl in enumerate(m.blocks)]
def make(m,mode,order,seed):
 mm=copy.deepcopy(m)
 for i,bl in enumerate(mm.blocks):
  old=bl.ff
  if mode=='static48':
   ix=order[i][:48];ff=b.FF(48)
   with torch.no_grad():ff.up.weight.copy_(old.up.weight[ix]);ff.up.bias.copy_(old.up.bias[ix]);ff.down.weight.copy_(old.down.weight[:,ix]);ff.down.bias.copy_(old.down.bias)
   bl.ff=ff
  elif mode!='dense':bl.ff=RouteFF(old,order[i],mode,seed+i)
 return mm
def train(m,bs):
 m.train();opt=torch.optim.AdamW([p for p in m.parameters() if p.requires_grad],lr=.001,weight_decay=.01);t=time.perf_counter()
 for x,y in bs:
  z=m(x);loss=F.cross_entropy(z.reshape(-1,V),y.flatten());aux=[l.ff.aux for l in m.blocks if isinstance(l.ff,RouteFF) and l.ff.mode!='flat_frozen']
  if aux:loss=loss+.25*sum(aux)
  opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
 return time.perf_counter()-t
@torch.no_grad()
def calibrate_skip(m,bs):
 m.eval();t=time.perf_counter()
 for bl in m.blocks:
  ff=bl.ff;ff.capture=True;ff.captured=[]
  for x,y in bs:m(x)
  ff.threshold.copy_(torch.cat(ff.captured).median());ff.capture=False;ff.captured=[]
 return time.perf_counter()-t
@torch.no_grad()
def evaluate(m,bs):
 m.eval();nll=n=correct=cost=0;counts=[None]*N
 for x,y in bs:
  z=m(x);nll+=F.cross_entropy(z.reshape(-1,V),y.flatten(),reduction='sum').item();correct+=(z.argmax(-1)==y).sum().item();n+=y.numel()
  for i,bl in enumerate(m.blocks):
   ff=bl.ff
   if isinstance(ff,RouteFF):
    cost+=ff.mac()*y.numel();c=torch.bincount(ff.last,minlength=ff.nexp).cpu().numpy();counts[i]=c if counts[i] is None else counts[i]+c
   else:cost+=2*D*ff.up.out_features*y.numel()
 return dict(nll=nll/n,ppl=math.exp(nll/n),acc=correct/n,tokens=n,ff_mac=cost/n,counts=[None if c is None else c.tolist() for c in counts])
@torch.no_grad()
def verify(m,bs):
 m.eval();err=ce=leak=0.;disagree=cnt=0;route=[bl.ff for bl in m.blocks if isinstance(bl.ff,RouteFF)]
 for x,y in bs:
  for ff in route:ff.sparse=True
  z=m(x)
  for ff in route:ff.sparse=False
  zz=m(x);err=max(err,(z-zz).abs().max().item());disagree+=(z.argmax(-1)!=zz.argmax(-1)).sum().item();cnt+=y.numel()
  for ff in route:ff.sparse=True
  _,cache=m(x[:1,:-1],use_cache=True);d,_=m(x[:1,-1:],cache,use_cache=True);ce=max(ce,(z[:1,-1:]-d).abs().max().item())
  x2=x.clone();x2[:,T//2:]=(x2[:,T//2:]+7)%V;z2=m(x2);leak=max(leak,(z[:,:T//2]-z2[:,:T//2]).abs().max().item())
 return dict(masked_sparse_error=err,masked_sparse_argmax_diff=disagree,verified_tokens=cnt,cache_error=ce,causal_error=leak)
@torch.no_grad()
def benchmark(models,x,seed):
 fns={};times={}
 for name,m in models.items():
  m.eval();_,cache=m(x[:1,:-1],use_cache=True);token=x[:1,-1:]
  fns[name,'prefill']=lambda m=m:m(x);fns[name,'decode']=lambda m=m,c=cache,t=token:m(t,c,use_cache=True)
 for key,fn in fns.items():
  for _ in range(8):fn()
  times[key]=[]
 rng=random.Random(seed)
 for _ in range(61):
  keys=list(fns);rng.shuffle(keys)
  for key in keys:
   t=time.perf_counter_ns();fns[key]();times[key].append((time.perf_counter_ns()-t)/1e6)
 return {name:{kind+'_'+q:float(np.quantile(times[name,kind],p)) for kind in ['prefill','decode'] for q,p in [('p10_ms',.1),('ms',.5),('p90_ms',.9)]} for name in models},times
def writecsv(name,rows):
 with open(R/name,'w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 t0=time.perf_counter();data,info=b.corpus();prev=json.loads((R/'prior_manifest.json').read_text())['splits'];assert all(info[k]['sha256']==prev[k]['sha256'] for k in info)
 raw=[];routes=[];checks=[];timings=[]
 for seed in [801,802,803]:
  torch.manual_seed(seed);m=b.LM();m.load_state_dict(torch.load(R/f'dense_{seed}.pt',weights_only=True)['state_dict']);tr,va,te=[data[k] for k in ['train','val','test']];cal=b.batches(tr,seed+31000,12);val=b.batches(va,seed+32000,16);test=b.batches(te,seed+33000,40);bs=b.batches(tr,seed+34000,STEPS);order=orders(m,cal);models={};records={};modes=MODES.copy();random.Random(seed+4).shuffle(modes)
  for mode in modes:
   mm=make(m,mode,order,seed+35000);sec=train(mm,bs);cal_sec=calibrate_skip(mm,val) if mode=='skip_learned' else 0.;v=evaluate(mm,val);r=evaluate(mm,test);check=verify(mm,test[:8]);assert check['masked_sparse_error']<3e-4 and check['cache_error']<3e-4 and check['causal_error']<3e-4,check
   checks.append(dict(seed=seed,mode=mode,**check));routes.append(dict(seed=seed,mode=mode,counts=json.dumps(r['counts'])));row=dict(seed=seed,mode=mode,params=sum(p.numel() for p in mm.parameters()),trainable=sum(p.numel() for p in mm.parameters() if p.requires_grad),train_sec=sec,cal_sec=cal_sec,val_nll=v['nll'],test_nll=r['nll'],test_ppl=r['ppl'],test_acc=r['acc'],test_tokens=r['tokens'],ff_mac=r['ff_mac'],train_tokens=STEPS*B*T,rotated_nll=float('nan'))
   route=[bl.ff for bl in mm.blocks if isinstance(bl.ff,RouteFF)]
   if route and mode!='skip_learned':
    for ff in route:ff.override=True
    row['rotated_nll']=evaluate(mm,test)['nll']
    for ff in route:ff.override=False
   models[mode]=mm;records[mode]=row;torch.save({'mode':mode,'seed':seed,'state_dict':mm.state_dict(),'orders':[o.tolist() for o in order]},R/f'trained_{mode}_{seed}.pt');print(seed,mode,'NLL',round(r['nll'],4),'MAC',round(r['ff_mac']), 'train',round(sec,3),flush=True)
  times,ts=benchmark(models,test[0][0],seed)
  for name,record in records.items():record.update(times[name])
  for mode,r in records.items():
   r.update(times[mode]);ref=records['dense'];r['gap']=r['test_nll']-ref['test_nll'];r['mac_ratio']=r['ff_mac']/(2*D*H*N);r['pass_quality_cost']=int(r['gap']<=.05 and r['mac_ratio']<=.55);r['pass_all']=int(r['pass_quality_cost'] and r['prefill_ms']<=.95*ref['prefill_ms'] and r['decode_ms']<=.95*ref['decode_ms']);raw.append(r)
  for (mode,kind),samples in ts.items():timings.extend(dict(seed=seed,mode=mode,kind=kind,iteration=i,ms=s) for i,s in enumerate(samples))
  writecsv('raw.csv',raw);writecsv('routes.csv',routes);writecsv('checks.csv',checks);writecsv('timings.csv',timings)
  print('finished',seed,flush=True)
 (R/'environment.json').write_text(json.dumps(dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,threads=torch.get_num_threads(),threadpools=threadpool_info(),wall_sec=time.perf_counter()-t0,config=dict(steps=STEPS,seeds=[801,802,803],D=D,H=H,N=N,T=T,B=B,V=V,criteria=dict(nll_gap=.05,mac_ratio=.55,latency_ratio=.95)),corpus=info),indent=2));print('DONE',time.perf_counter()-t0,flush=True)
if __name__=='__main__':main()
