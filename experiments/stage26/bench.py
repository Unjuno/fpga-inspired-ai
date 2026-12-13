"""Stage 26: 2^3 factorial composition of gradient gating, lifetime and optimizer schedules."""
import sys,pathlib,importlib.util,copy,random,time,json,platform,os,itertools,hashlib,subprocess
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'stage22'))
from bench import make,groups,loss,train,corpus,batches,evaluate,torch,nn,F,threadpool_info
sys.path.insert(0,str(R.parent/'stage20'))
from experiment import saved,packed
from torch.autograd.function import once_differentiable
spec=importlib.util.spec_from_file_location('adam25',R.parent/'stage25'/'bench.py')
adam=importlib.util.module_from_spec(spec);spec.loader.exec_module(adam)
SEEDS=range(2601,2606);PRE=280;STEPS=180
MODES=[''.join(map(str,b)) for b in itertools.product((0,1),repeat=3)]+['short']
class Selective(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w,d):
  p=F.linear(x,w);g,u=p.chunk(2,-1);ctx.save_for_backward(x,w,d,p)
  return F.linear(F.silu(g)*u,d)
 @staticmethod
 @once_differentiable
 def backward(ctx,dy):
  x,w,d,p=ctx.saved_tensors;g,u=p.chunk(2,-1);s=F.silu(g);dy=dy.contiguous()
  dx_needed,dw_needed,dd_needed=ctx.needs_input_grad
  dd=dy.T@(s*u) if dd_needed else None
  dx=dw=None
  if dx_needed or dw_needed:
   da=dy@d;dp=torch.empty_like(p);dg,du=dp.chunk(2,-1)
   torch.mul(da,s,out=du);da.mul_(u)
   torch.ops.aten.silu_backward.grad_input(da,g,grad_input=dg)
   if dx_needed:dx=dp@w
   if dw_needed:dw=dp.T@x
  return dx,dw,dd
class FF(nn.Module):
 def __init__(self,old):
  super().__init__();self.down=old.down;self.pack=old.pack
 def forward(self,x):return Selective.apply(x.reshape(-1,x.shape[-1]),self.pack.weight,self.down.weight).reshape(x.shape)
def config(mode):return (0,0,0) if mode=='short' else tuple(map(int,mode))
def set_gate(gg,gate,i,seed):
 for j,g in enumerate(gg):
  for p in g:p.requires_grad_(not gate or j==(i+seed)%3)
def dump(p,obj):p.write_text(json.dumps(obj,separators=(',',':'))+'\n')
def audit(seed,m,xy,lib):
 x,y=xy;rows=[]
 for gate in (0,1):
  ref=copy.deepcopy(m);alt=copy.deepcopy(m)
  for b in alt.blocks:b.ff=FF(b.ff)
  set_gate(groups(ref),gate,0,seed);set_gate(groups(alt),gate,0,seed)
  a=loss(ref,x,y);b=loss(alt,x,y);a.backward();b.backward();err=rel=0.;missing=0
  for (n,p),(n2,q) in zip(ref.named_parameters(),alt.named_parameters()):
   assert n==n2 and (p.grad is None)==(q.grad is None)
   if p.grad is None:missing+=1;continue
   e=p.grad.double()-q.grad.double();err=max(err,float(e.abs().max()));rel=max(rel,float(e.norm()/p.grad.double().norm().clamp_min(1e-12)))
  assert missing==4*gate and rel<1e-5 and abs(float(a.detach()-b.detach()))<1e-5
  rows.append(dict(gate=gate,missing=missing,loss_diff=float((a-b).detach()),max_grad_abs=err,max_grad_rel=rel))
 # Verify actual frozen-weight GEMM elimination even with custom autograd.
 from torch.profiler import profile,ProfilerActivity
 gen=torch.Generator().manual_seed(seed);xx=torch.randn(7,13,generator=gen).requires_grad_();ww=torch.randn(38,13,generator=gen);dd=torch.randn(13,19,generator=gen);dy=torch.randn(7,13,generator=gen)
 counts={}
 for keep in (0,1):
  for gate in (0,1):
   ww.requires_grad_(not gate);dd.requires_grad_(not gate)
   with profile(activities=[ProfilerActivity.CPU]) as p:
    z=Selective.apply(xx,ww,dd) if keep else packed(xx,ww,dd)
    torch.autograd.grad(z,(xx,) if gate else (xx,ww,dd),dy)
   counts[f'{keep}{gate}']=sum(r.count for r in p.key_averages() if r.key=='aten::mm')
 assert counts=={'00':6,'01':4,'10':6,'11':4},counts
 return dict(seed=seed,grad=rows,mm_calls=counts,optimizer=adam.audit(seed,lib))
def run(m,bs,mode,seed,lib):
 gate,keep,stream=config(mode);m.train()
 if keep:
  for b in m.blocks:b.ff=FF(b.ff)
 o=adam.opt(m.parameters(),'stream_batch' if stream else 'fused',lib);gg=groups(m)
 # Untimed, no update: save-storage sampling for each phase and warm backward.
 mem=[]
 for i in range(3):
  set_gate(gg,gate,i,seed);o.zero_grad();x,y=bs[i]
  z,n=saved(lambda:loss(m,x,y),m.parameters());mem.append(n);z.backward()
 o.zero_grad();curve=[];step_ns=[];blocks=[];start=time.perf_counter_ns();block_start=start
 for i,(x,y) in enumerate(bs):
  set_gate(gg,gate,i,seed);o.set_lr(.002*(1-.5*i/STEPS));o.zero_grad();z=loss(m,x,y);z.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True)
  t=time.perf_counter_ns();o.step();step_ns.append(time.perf_counter_ns()-t)
  if (i+1)%15==0:
   curve.append(float(z.detach()));now=time.perf_counter_ns();blocks.append(now-block_start);block_start=now
 ns=time.perf_counter_ns()-start
 expected=[sum(not gate or j==(i+seed)%3 for i in range(len(bs))) for j in range(3)]
 assert all(int(o.state[p]['step'])==e for g,e in zip(gg,expected) for p in g)
 gp={id(p) for g in gg for p in g};assert all(int(o.state[p]['step'])==len(bs) for p in m.parameters() if id(p) not in gp)
 for p in m.parameters():p.requires_grad_(True)
 return dict(mode=mode,ns=ns,step_ns=step_ns,block_ns=blocks,curve=curve,saved_bytes=mem,ff_updates=expected,steps=len(bs))
def main():
 seed=int(sys.argv[1]);assert seed in SEEDS;lib=adam.build();data,manifest,_=corpus();m=make(seed);assert sum(p.numel() for p in m.parameters())==446112
 pre=train(m,batches(data['train'],seed+10000,PRE),'dense',seed,PRE);bs=batches(data['train'],seed+20000,STEPS);test=batches(data['test'],26400,24);a=audit(seed,m,bs[0],lib)
 env=dict(cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),python=platform.python_version(),torch=torch.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),clock='uncontrolled',flags=adam.FLAGS,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],threadpools=threadpool_info());assert len(env['affinity'])==env['threads']==1
 rows=[];order=MODES.copy();random.Random(seed+41).shuffle(order);refweights={}
 for mode in order:
  z=copy.deepcopy(m);r=run(z,bs[:165] if mode=='short' else bs,mode,seed,lib);r.update(seed=seed,nll=evaluate(z,test));rows.append(r)
  refweights[mode]=torch.cat([p.detach().flatten() for p in z.parameters()]);print(seed,mode,round(r['nll'],7),round(r['ns']/1e9,4),r['saved_bytes'],flush=True)
 for r in rows:
  mode=r['mode'];ref='short' if mode=='short' else mode[0]+'00';r['same_gate_weight_max']=float((refweights[mode]-refweights[ref]).abs().max())
 dump(R/f'seed_{seed}.json',dict(seed=seed,environment=env,manifest=manifest,pretrain=pre,audit=a,training=rows))
if __name__=='__main__':main()
