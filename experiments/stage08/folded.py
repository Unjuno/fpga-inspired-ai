import latent as l, run as a, base as b
import torch, math, numpy as np,time,copy
from torch import nn
from torch.nn import functional as F
R=a.R;D,N,T,B,V,H,W=a.D,a.N,a.T,a.B,a.V,a.H,a.W
class FoldBlock(nn.Module):
 def __init__(self,old):
  super().__init__();self.n1=copy.deepcopy(old.n1);self.n2=copy.deepcopy(old.n2);self.ff=copy.deepcopy(old.ff);self.down=copy.deepcopy(old.down);self.r=old.r;r=self.r;self.fq=nn.Linear(D,H*r);self.fo=nn.Linear(H*r,D)
  with torch.no_grad():
   wk,wv=old.up.weight.reshape(2,H,W,r).unbind(0);q=old.q.weight.reshape(H,W,D);qb=old.q.bias.reshape(H,W);wo=old.proj.weight.reshape(D,H,W)
   self.fq.weight.copy_(torch.einsum('hwr,hwd->hrd',wk,q).reshape(H*r,D));self.fq.bias.copy_(torch.einsum('hwr,hw->hr',wk,qb).flatten());self.fo.weight.copy_(torch.einsum('dhw,hwr->dhr',wo,wv).reshape(D,H*r));self.fo.bias.copy_(old.proj.bias+old.proj.weight@old.up.bias[D:])
 def forward(self,x,cache=None,use_cache=False):
  bs,t,_=x.shape;z=self.n1(x);q=self.fq(z).reshape(bs,t,H,self.r).transpose(1,2);c=self.down(z);c=c if cache is None else torch.cat([cache,c],1)
  if cache is None:
   y=F.scaled_dot_product_attention(q,c[:,None],c[:,None],is_causal=True,scale=1/math.sqrt(W),enable_gqa=True).transpose(1,2).reshape(bs,t,H*self.r)
  else:
   assert t==1
   p=(torch.bmm(q[:,:,0],c.transpose(1,2))/math.sqrt(W)).softmax(-1);y=torch.bmm(p,c).reshape(bs,1,H*self.r)
  x=x+self.fo(y);x=x+self.ff(self.n2(x));return x,c if use_cache else None
class FoldLM(l.LatentLM):
 def __init__(self,m):
  nn.Module.__init__(self);self.emb=copy.deepcopy(m.emb);self.pos=copy.deepcopy(m.pos);self.norm=copy.deepcopy(m.norm);self.head=copy.deepcopy(m.head);self.head.weight=self.emb.weight;self.blocks=nn.ModuleList([FoldBlock(bl) for bl in m.blocks]);self.r=m.r

def main():
 data,info=b.corpus();tr,te=data['train'],data['test'];rows=[];st=time.perf_counter()
 for seed in a.SEEDS:
  torch.manual_seed(seed);test=b.batches(te,seed+9000,40);m=b.LM();b.train(m,tr,a.STEPS,seed+1000,.003);dense=b.LM();dense.load_state_dict(torch.load(R/f'dense_{seed}.pt',weights_only=True)['state_dict']);models={'dense':dense};pairs={}
  for r in [48,24,12]:
   lm=l.LatentLM(dense if r==48 else m,r)
   if r!=48:b.train(lm,tr,a.FT,seed+2000,.001)
   fm=FoldLM(lm);models[f'latent{r}']=lm;models[f'fold{r}']=fm;pairs[f'fold{r}']=lm
   torch.save({'seed':seed,'rank':r,'state_dict':lm.state_dict()},R/f'latent{r}_{seed}.pt')
  for model in models.values():model.eval()
  ts=l.timings(models,test[0][0],seed)
  for n,mm in models.items():
   q=l.bench(mm,test[0][0],seed,pairs.get(n));nll,acc,nt=b.evaluate(mm,test)
   maxfull=0.;maxdecode=0.
   if n in pairs:
    orig=pairs[n];
    with torch.no_grad():
     for x,_ in test:
      maxfull=max(maxfull,(mm(x)-orig(x)).abs().max().item());_,c1=mm(x[:,:-1],use_cache=True);_,c2=orig(x[:,:-1],use_cache=True);z1,_=mm(x[:,-1:],c1,use_cache=True);z2,_=orig(x[:,-1:],c2,use_cache=True);maxdecode=max(maxdecode,(z1-z2).abs().max().item())
    assert max(maxfull,maxdecode)<2e-4,(n,maxfull,maxdecode)
   rows.append(dict(seed=seed,name=n,params=sum(p.numel() for p in mm.parameters()),test_nll=nll,test_ppl=math.exp(nll),test_acc=acc,test_tokens=nt,max_full_vs_unfolded=maxfull,max_decode_vs_unfolded=maxdecode,**q,**ts[n]));print(seed,n,round(math.exp(nll),4),round(ts[n]['decode_p50_ms'],4),maxfull,maxdecode,flush=True)
  a.save('folded.csv',rows)
 print('folded seconds',time.perf_counter()-st,flush=True)
if __name__=='__main__':main()
