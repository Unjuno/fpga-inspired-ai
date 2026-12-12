import sys,pathlib,copy,random,time,json
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'stage22'))
from bench import make,groups,loss,optimizer,train,corpus,batches,evaluate,torch
MODES=('dense','rotate','random','stale','probe')
def run(m,bs,mode,seed):
 opt=optimizer(m);gg=groups(m);rng=random.Random(seed);score=[1.,1.,1.];age=[0]*3;counts=[0]*3;trace=[];start=time.perf_counter()
 for i,(x,y) in enumerate(bs):
  if mode=='dense' or (mode=='probe' and i%15==0): active=list(range(3))
  elif mode=='rotate':active=[(i+seed)%3]
  elif mode=='random':active=[rng.randrange(3)]
  else:active=[max(range(3),key=lambda j:(age[j]>=5,score[j]*(1+age[j]/5),age[j],-j))]
  opt.zero_grad(set_to_none=True)
  for j,g in enumerate(gg):
   for p in g:p.requires_grad_(j in active)
  opt.param_groups[0]['lr']=.002*(1-.5*i/len(bs))
  z=loss(m,x,y);z.backward()
  for j,g in enumerate(gg):
   if j in active:
    assert all(p.grad is not None for p in g)
    if mode in ('stale','probe'):score[j]=sum(float(p.grad.detach().square().sum()) for p in g)**.5
    counts[j]+=1;age[j]=0
   else:
    assert all(p.grad is None for p in g);age[j]+=1
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True);opt.step()
  trace.append(active)
 elapsed=time.perf_counter()-start
 for p in m.parameters():p.requires_grad_(True)
 return dict(seconds=elapsed,counts=counts,trace=trace)
def main():
 data,manifest,_=corpus();rows=[]
 for seed in range(2301,2306):
  m=make(seed);train(m,batches(data['train'],seed+10000,280),'dense',seed,280)
  bs=batches(data['train'],seed+20000,180);test=batches(data['test'],23400,24)
  modes=list(MODES);random.Random(seed+41).shuffle(modes)
  for mode in modes:
   z=copy.deepcopy(m);r=run(z,bs,mode,seed);r.update(seed=seed,mode=mode,nll=evaluate(z,test));rows.append(r)
   (R/'results.json').write_text(json.dumps(rows))
   print(seed,mode,r['nll'],r['seconds'],flush=True)
 (R/'manifest.json').write_text(json.dumps(manifest))
if __name__=='__main__':main()
