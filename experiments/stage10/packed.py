"""Inference export: combine shared and selected FFNs into a contiguous branch."""
import base as b
import run as r
import torch, numpy as np, random, time, copy, pathlib, json
from torch import nn
from torch.nn import functional as F
R=pathlib.Path(__file__).parent
D,H,N,T,B,V=b.D,b.H,b.N,b.T,b.B,b.V
class PackedFF(nn.Module):
 def __init__(self,ff):
  super().__init__();assert ff.mode in ('shared_learned','flat_learned')
  self.router=copy.deepcopy(ff.router);self.branches=nn.ModuleList()
  for j in range(ff.nexp):
   a=ff.shared+j*ff.width;ix=torch.cat((torch.arange(ff.shared),torch.arange(a,a+ff.width)))
   branch=b.FF(len(ix))
   with torch.no_grad():
    branch.up.weight.copy_(ff.up.weight[ix]);branch.up.bias.copy_(ff.up.bias[ix]);branch.down.weight.copy_(ff.down.weight[:,ix]);branch.down.bias.copy_(ff.down.bias)
   self.branches.append(branch)
 def forward(self,x):
  z=x.reshape(-1,D);idx=self.router(z).argmax(-1)
  if len(z)==1:return self.branches[int(idx.item())](z).reshape(x.shape)
  out=torch.empty_like(z)
  for j,branch in enumerate(self.branches):
   ix=(idx==j).nonzero(as_tuple=True)[0]
   if len(ix):out.index_copy_(0,ix,branch(z.index_select(0,ix)))
  return out.reshape(x.shape)
def load(seed,mode):
 ck=torch.load(R/f'trained_{mode}_{seed}.pt',weights_only=True);m=r.make(b.LM(),mode,[torch.tensor(o) for o in ck['orders']],seed);m.load_state_dict(ck['state_dict']);return m.eval()
def pack(m):
 m=copy.deepcopy(m)
 for bl in m.blocks:bl.ff=PackedFF(bl.ff)
 return m.eval()
@torch.inference_mode()
def compare(a,p,bs):
 err=ce=nn=np_=0.;nd=cnt=0
 for x,y in bs:
  za=a(x);zp=p(x);err=max(err,(za-zp).abs().max().item());nd+=(za.argmax(-1)!=zp.argmax(-1)).sum().item();cnt+=y.numel();nn+=F.cross_entropy(za.flatten(0,1),y.flatten(),reduction='sum').item();np_+=F.cross_entropy(zp.flatten(0,1),y.flatten(),reduction='sum').item()
  _,ca=a(x[:1,:-1],use_cache=True);_,cp=p(x[:1,:-1],use_cache=True);da,_=a(x[:1,-1:],ca,use_cache=True);dp,_=p(x[:1,-1:],cp,use_cache=True);ce=max(ce,(da-dp).abs().max().item())
 return dict(max_abs_logit=err,decode_max_abs=ce,argmax_disagree=nd,tokens=cnt,original_nll=nn/cnt,packed_nll=np_/cnt)
@torch.inference_mode()
def timing(models,bs,seed):
 fns={};samples={};rng=random.Random(seed)
 for name,m in models.items():
  for batch in (1,8,32):
   x=torch.cat([a for a,_ in bs[:4]])[:batch]
   fns[name,'prefill',batch]=lambda m=m,x=x:m(x)
   if batch in (1,8):
    _,cache=m(x[:,:-1],use_cache=True);tok=x[:,-1:]
    fns[name,'decode',batch]=lambda m=m,c=cache,t=tok:m(t,c,use_cache=True)
 for key,fn in fns.items():
  for _ in range(8):fn()
  samples[key]=[]
 for _ in range(61):
  keys=list(fns);rng.shuffle(keys)
  for key in keys:
   t=time.perf_counter_ns();fns[key]();samples[key].append((time.perf_counter_ns()-t)/1e6)
 return samples
def main():
 t=time.perf_counter();data,info=b.corpus();prev=json.loads((R/'prior_manifest.json').read_text())['splits'];assert all(info[k]['sha256']==prev[k]['sha256'] for k in info)
 rows=[];checks=[];raw=[]
 for seed in (801,802,803):
  models={mode:load(seed,mode) for mode in ('dense','static48','flat_learned','shared_learned')};test=b.batches(data['test'],seed+33000,40)
  g=torch.Generator().manual_seed(seed+49000);random_bs=[(torch.randint(V,(B,T),generator=g),torch.zeros((B,T),dtype=torch.long)) for _ in range(8)]
  for mode in ('flat_learned','shared_learned'):
   m=models[mode];p=pack(m);models[mode+'_packed']=p
   for subset,bs in [('test',test),('random',random_bs)]:
    c=compare(m,p,bs);assert c['max_abs_logit']<3e-4 and c['decode_max_abs']<3e-4,c
    checks.append(dict(seed=seed,mode=mode,subset=subset,**c))
   torch.save(dict(seed=seed,mode=mode,state_dict=p.state_dict()),R/f'packed_{mode}_{seed}.pt')
  for (mode,phase,batch),samples in timing(models,test,seed).items():
   m=models[mode];rows.append(dict(seed=seed,mode=mode,phase=phase,batch=batch,params=sum(p.numel() for p in m.parameters()),median_ms=float(np.median(samples)),p10_ms=float(np.quantile(samples,.1)),p90_ms=float(np.quantile(samples,.9))))
   raw.extend(dict(seed=seed,mode=mode,phase=phase,batch=batch,iteration=i,ms=v) for i,v in enumerate(samples))
  print('finished',seed,flush=True)
 for name,arr in [('packed_results.csv',rows),('packed_checks.csv',checks),('packed_timings.csv',raw)]:r.writecsv(name,arr)
 print('seconds',time.perf_counter()-t,flush=True)
if __name__=='__main__':main()
