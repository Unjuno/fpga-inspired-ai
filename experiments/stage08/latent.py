import run as a
import base as b
import torch,copy,math,time,json,sys,numpy as np
from torch import nn
from torch.nn import functional as F
R=a.R;D,N,T,B,V,H,W=a.D,a.N,a.T,a.B,a.V,a.H,a.W
class LatentBlock(nn.Module):
 def __init__(self,old,r):
  super().__init__();self.r=r;self.n1=copy.deepcopy(old.n1);self.n2=copy.deepcopy(old.n2);self.ff=copy.deepcopy(old.ff);self.proj=copy.deepcopy(old.proj);self.q=nn.Linear(D,D);self.down=nn.Identity() if r==D else nn.Linear(D,r,bias=False);self.up=nn.Linear(r,2*D)
  with torch.no_grad():
   w=old.qkv.weight[D:];self.q.weight.copy_(old.qkv.weight[:D]);self.q.bias.copy_(old.qkv.bias[:D]);self.up.bias.copy_(old.qkv.bias[D:]);
   if r==D:self.up.weight.copy_(w)
   else:
    u,s,vh=torch.linalg.svd(w,full_matrices=False);self.down.weight.copy_(vh[:r]);self.up.weight.copy_(u[:,:r]*s[:r]);
 def forward(self,x,cache=None,use_cache=False):
  bs,t,_=x.shape;z=self.n1(x);q=self.q(z).reshape(bs,t,H,W).transpose(1,2);c=self.down(z)
  if cache is not None:c=torch.cat([cache,c],1)
  if cache is None:
   k,v=self.up(c).reshape(bs,t,2,H,W).permute(2,0,3,1,4).unbind(0);y=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(bs,t,D);o=self.proj(y)
  else:
   # K bias is constant across source tokens, so cancels in softmax. V bias is added after weighted sum.
   wk,wv=self.up.weight.reshape(2,H,W,self.r).unbind(0);q2=torch.einsum('bhtw,hwr->bhtr',q,wk);p=(torch.einsum('bhtr,bsr->bhts',q2,c)/math.sqrt(W)).softmax(-1);s=torch.einsum('bhts,bsr->bhtr',p,c);y=torch.einsum('bhtr,hwr->bhtw',s,wv).transpose(1,2).reshape(bs,t,D)+self.up.bias[D:];o=self.proj(y)
  x=x+o;x=x+self.ff(self.n2(x));return x,c if use_cache else None
class LatentLM(nn.Module):
 def __init__(self,m,r):
  super().__init__();self.emb=copy.deepcopy(m.emb);self.pos=copy.deepcopy(m.pos);self.norm=copy.deepcopy(m.norm);self.head=copy.deepcopy(m.head);self.head.weight=self.emb.weight;self.blocks=nn.ModuleList([LatentBlock(bl,r) for bl in m.blocks]);self.r=r
 def forward(self,x,cache=None,use_cache=False):
  off=0 if cache is None else cache[0].shape[1];h=self.emb(x)+self.pos(torch.arange(off,off+x.shape[1]));cs=[]
  for i,bl in enumerate(self.blocks):h,c=bl(h,None if cache is None else cache[i],use_cache);cs.append(c)
  z=self.head(self.norm(h));return (z,cs) if use_cache else z
@torch.no_grad()
def bench(m,xx,seed,reference=None):
 m.eval();prompt=xx[:1,:-1];token=xx[:1,-1:];_,cache=m(prompt,use_cache=True);z,ca=m(token,cache,use_cache=True);err=(z[:,0]-m(xx[:1])[:,-1]).abs().max().item();assert err<2e-4;cb=sum(x.numel()*x.element_size() for x in ca) if isinstance(m,LatentLM) else a.cachebytes(ca);rd=0 if reference is None else float((reference(xx)-m(xx)).abs().max());return dict(cache_bytes=cb,cache_err=err,full_ref_maxerr=rd)
@torch.no_grad()
def timings(models,xx,seed):
 out={n:{} for n in models};rng=np.random.default_rng(seed);cache={n:m(xx[:1,:-1],use_cache=True)[1] for n,m in models.items()};tok=xx[:1,-1:]
 for kind in ['prefill','decode']:
  def call(n):return models[n](xx) if kind=='prefill' else models[n](tok,cache[n],use_cache=True)
  for _ in range(5):
   for n in models:call(n)
  ar={n:[] for n in models}
  for _ in range(51):
   for n in rng.permutation(list(models)):
    t=time.perf_counter_ns();call(n);ar[n].append((time.perf_counter_ns()-t)/1e6)
  for n in models:
   for s,q in [('p10',.1),('p50',.5),('p90',.9)]:out[n][kind+'_'+s+'_ms']=float(np.quantile(ar[n],q))
 return out

def main():
 data,info=b.corpus();tr,va,te=[data[k] for k in ['train','val','test']];rows=[];st=time.perf_counter()
 for seed in a.SEEDS:
  torch.manual_seed(seed);test=b.batches(te,seed+9000,40);val=b.batches(va,seed+8000,12);m=b.LM();b.train(m,tr,a.STEPS,seed+1000,.003);dense=b.LM();dense.load_state_dict(torch.load(R/f'dense_{seed}.pt',weights_only=True)['state_dict']);dense.eval();models={'dense':dense,'exact48':LatentLM(dense,48)};secs={'dense':0.,'exact48':0.}
  for r in [24,12]:
   mm=LatentLM(m,r);secs[f'latent{r}']=b.train(mm,tr,a.FT,seed+2000,.001);models[f'latent{r}']=mm
  for model in models.values():model.eval()
  ts=timings(models,test[0][0],seed)
  for name,mm in models.items():
   v=b.evaluate(mm,val);t=b.evaluate(mm,test);q=bench(mm,test[0][0],seed,dense if name=='exact48' else None);row=dict(seed=seed,name=name,rank=mm.r if isinstance(mm,LatentLM) else 96,params=sum(p.numel() for p in mm.parameters()),ft_sec=secs[name],val_nll=v[0],test_nll=t[0],test_ppl=math.exp(t[0]),test_acc=t[1],test_tokens=t[2],**q,**ts[name]);rows.append(row);print(name,seed,round(row['test_ppl'],4),row['cache_bytes'],row['full_ref_maxerr'],row['decode_p50_ms'],flush=True)
  a.save('latent.csv',rows)
 print('latent seconds',time.perf_counter()-st,flush=True)
if __name__=='__main__':main()
