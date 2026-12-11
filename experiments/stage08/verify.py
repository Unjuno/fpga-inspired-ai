import folded as f,latent as l,run as a,base as b
import torch,numpy as np,time
from torch.nn import functional as F
@torch.no_grad()
def main():
 data,_=b.corpus();rows=[]
 for seed in a.SEEDS:
  dense=b.LM();dense.load_state_dict(torch.load(a.R/f'dense_{seed}.pt',weights_only=True)['state_dict']);dense.eval();fold=f.FoldLM(l.LatentLM(dense,48)).eval();tests=b.batches(data['test'],seed+9000,40);mx=md=0.;nr=nd=dis=0
  for x,_ in tests:
   z1=dense(x);z2=fold(x);mx=max(mx,(z1-z2).abs().max().item());dis+=(z1.argmax(-1)!=z2.argmax(-1)).sum().item();nr+=z1.numel();_,c1=dense(x[:,:-1],use_cache=True);_,c2=fold(x[:,:-1],use_cache=True);s1,_=dense(x[:,-1:],c1,use_cache=True);s2,_=fold(x[:,-1:],c2,use_cache=True);md=max(md,(s1-s2).abs().max().item());nd+=s1.numel()
  assert max(mx,md)<2e-4;assert dis==0
  # Projection outputs as tuples, pre-slice weights/biases outside timing; no concatenation overhead.
  x=tests[0][0];bl=dense.blocks[0];h=bl.n1(dense.emb(x)+dense.pos(torch.arange(x.shape[1])));ws=bl.qkv.weight.split(a.D,0);bs=bl.qkv.bias.split(a.D,0)
  def fused():return bl.qkv(h).split(a.D,-1)
  def split():return tuple(F.linear(h,w,bi) for w,bi in zip(ws,bs))
  e=max((u-v).abs().max().item() for u,v in zip(fused(),split()));assert e<1e-5
  arr=[[],[]];fs=[fused,split]
  for _ in range(10):fused();split()
  for j in range(101):
   for i in [j%2,1-j%2]:
    t=time.perf_counter_ns();fs[i]();arr[i].append((time.perf_counter_ns()-t)/1e6)
  rows.append(dict(seed=seed,full_logit_values=nr,decode_logit_values=nd,full_max_abs_error=mx,decode_max_abs_error=md,argmax_disagreements=dis,qkv_max_abs_error=e,fused_ms=float(np.median(arr[0])),split_ms=float(np.median(arr[1]))));print(rows[-1],flush=True)
 a.save('verify.csv',rows)
if __name__=='__main__':main()
