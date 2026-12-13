import sys,pathlib,copy,random,time,json,statistics as st,platform,os
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'stage22'))
from bench import make,groups,loss,optimizer,train,corpus,batches,evaluate,torch
MODES=('rotate','biased','raw','relative')
def run(m,bs,mode,seed):
 opt=optimizer(m);gg=groups(m);score=[1.]*3;age=[0]*3;counts=[0]*3;trace=[];start=time.perf_counter()
 for i,(x,y) in enumerate(bs):
  if mode=='rotate':j=(i+seed)%3
  elif mode=='biased':j=(0,1,0,2,0)[i%5]
  else:j=max(range(3),key=lambda k:(age[k]>=5,score[k]*(1+age[k]/5),age[k],-k))
  opt.zero_grad(set_to_none=True)
  for k,g in enumerate(gg):
   for p in g:p.requires_grad_(k==j)
  opt.param_groups[0]['lr']=.002*(1-.5*i/len(bs))
  z=loss(m,x,y);z.backward()
  if mode in ('raw','relative'):
   a=sum(float(p.grad.detach().square().sum()) for p in gg[j])**.5
   if mode=='relative':a/=max(1e-12,sum(float(p.detach().square().sum()) for p in gg[j])**.5)
   score[j]=a
  for k in range(3):age[k]=0 if k==j else age[k]+1
  counts[j]+=1;trace.append(j)
  torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True);opt.step()
 elapsed=time.perf_counter()-start
 for p in m.parameters():p.requires_grad_(True)
 return dict(seconds=elapsed,counts=counts,trace=trace)
def main():
 data,manifest,_=corpus();rows=[]
 for seed in range(2401,2406):
  m=make(seed);train(m,batches(data['train'],seed+10000,280),'dense',seed,280)
  bs=batches(data['train'],seed+20000,180);test=batches(data['test'],24400,24)
  modes=list(MODES);random.Random(seed+41).shuffle(modes)
  for mode in modes:
   z=copy.deepcopy(m);r=run(z,bs,mode,seed);r.update(seed=seed,mode=mode,nll=evaluate(z,test));rows.append(r)
   (R/'results.json').write_text(json.dumps(rows))
   print(seed,mode,r['nll'],r['seconds'],flush=True)
 (R/'manifest.json').write_text(json.dumps(manifest))
 (R/'environment.json').write_text(json.dumps(dict(cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),python=platform.python_version(),torch=torch.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),clock='uncontrolled')))
if __name__=='__main__':main()
