"""Stage 20: lifetime-aware exact SwiGLU scheduling, CPU FP32, first-order only."""
import sys, pathlib, time, random, copy, json, os, platform, hashlib
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'stage18'))
from run import LM, corpus, batches, evaluate, torch, nn, F, threadpool_info
from torch.utils.checkpoint import checkpoint
from torch.autograd.function import once_differentiable
MODES=('packed','checkpoint','selective','full')
SEEDS=range(2001,2006)
SHAPES=((256,96,192),(512,256,768))
REPS=12; STEPS=80

def packed(x,w,d):
 g,u=F.linear(x,w).chunk(2,-1)
 return F.linear(F.silu(g)*u,d)

class Schedule(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w,d,keep):
  p=F.linear(x,w);g,u=p.chunk(2,-1)
  ctx.keep=keep
  ctx.save_for_backward(x,w,d,p) if keep else ctx.save_for_backward(x,w,d)
  return F.linear(F.silu(g)*u,d)
 @staticmethod
 @once_differentiable
 def backward(ctx,dy):
  x,w,d,*rest=ctx.saved_tensors
  p=rest[0] if ctx.keep else F.linear(x,w)
  g,u=p.chunk(2,-1);s=F.silu(g);a=s*u
  dy=dy.contiguous();dd=dy.T@a;da=dy@d
  dp=torch.empty_like(p);dg,du=dp.chunk(2,-1)
  torch.mul(da,s,out=du);da.mul_(u)
  torch.ops.aten.silu_backward.grad_input(da,g,grad_input=dg)
  return dp@w,dp.T@x,dd,None

def op(mode,x,w,d):
 if mode=='packed':return packed(x,w,d)
 if mode=='checkpoint':return checkpoint(packed,x,w,d,use_reentrant=False,preserve_rng_state=False)
 return Schedule.apply(x,w,d,mode=='selective')

class FF(nn.Module):
 def __init__(self,old,mode):
  super().__init__();self.mode=mode
  self.w=nn.Parameter(torch.cat([old.gate.weight.detach(),old.up.weight.detach()]));self.d=nn.Parameter(old.down.weight.detach().clone())
 def forward(self,x):
  return op(self.mode,x.reshape(-1,x.shape[-1]),self.w,self.d).reshape(x.shape)

def saved(fn,parameters):
 exclude={p.untyped_storage().data_ptr() for p in parameters};sizes={}
 def pack(t):
  s=t.untyped_storage();ptr=s.data_ptr()
  if ptr not in exclude and s.nbytes():sizes[ptr]=s.nbytes()
  return t.detach()
 with torch.autograd.graph.saved_tensors_hooks(pack,lambda x:x):y=fn()
 return y,sum(sizes.values())

def cmp(a,b):
 return [float((a-b).abs().max()),float((a-b).norm()/b.norm().clamp_min(1e-12))]

def micro(seed):
 torch.manual_seed(seed);rng=random.Random(seed);rows=[]
 for n,d,m in SHAPES:
  x=torch.randn(n,d).requires_grad_();w=(torch.randn(2*m,d)/d**.5).requires_grad_();v=(torch.randn(d,m)/m**.5).requires_grad_();dy=torch.randn(n,d)/n**.5
  params=(x,w,v)
  def call(mode,mem=False):
   fn=lambda:op(mode,*params)
   y,b=saved(fn,(w,v)) if mem else (fn(),0)
   return y,torch.autograd.grad(y,params,dy),b
  y0,g0,_=call('packed');local={}
  for mode in MODES:
   y,g,b=call(mode,True);errors=[cmp(y,y0)]+[cmp(a,z) for a,z in zip(g,g0)]
   assert max(e[1] for e in errors)<1e-5,(seed,n,mode,errors)
   local[mode]=dict(seed=seed,n=n,d=d,m=m,mode=mode,saved_bytes=b,error=errors,ns=[])
   for _ in range(3):call(mode)
  for _ in range(REPS):
   order=list(MODES);rng.shuffle(order)
   for mode in order:
    start=time.perf_counter_ns();call(mode);local[mode]['ns'].append(time.perf_counter_ns()-start)
  rows.extend(local.values())
 return rows

def model(seed,data):
 torch.manual_seed(seed);base=LM();tr=batches(data['train'],seed+10000,STEPS);test=batches(data['test'],20400,24)
 order=list(MODES);random.Random(seed+1).shuffle(order);rows=[]
 for mode in order:
  m=copy.deepcopy(base)
  for b in m.blocks:b.ff=FF(b.ff,mode)
  opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01)
  def loss(x,y):return F.cross_entropy(m(x).flatten(0,1),y.flatten())
  m.train();x,y=tr[0];l,mem=saved(lambda:loss(x,y),m.parameters());l.backward();opt.zero_grad(set_to_none=True)
  start=time.perf_counter_ns();curve=[]
  for i,(x,y) in enumerate(tr):
   opt.param_groups[0]['lr']=.002*(1-.5*i/STEPS);opt.zero_grad(set_to_none=True);l=loss(x,y);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step()
   if (i+1)%10==0:curve.append(float(l.detach()))
  elapsed=time.perf_counter_ns()-start;nll=evaluate(m,test)
  rows.append(dict(seed=seed,mode=mode,ns=elapsed,saved_bytes=mem,nll=nll,curve=curve))
 return rows

def main():
 data,manifest,_=corpus();(R/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 env=dict(python=platform.python_version(),torch=torch.__version__,cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),clock='uncontrolled',dtype='float32',threadpools=threadpool_info(),stage18_git_blob='779d39314c033f8f30f65230dcf3da60598bf5ab')
 (R/'environment.json').write_text(json.dumps(env,indent=2)+'\n')
 torch.manual_seed(20);p=[torch.randn(*s,dtype=torch.float64,requires_grad=True) for s in [(2,3),(8,3),(3,4)]]
 for mode in ('selective','full'):assert torch.autograd.gradcheck(lambda *a:op(mode,*a),p)
 a=[];b=[]
 for seed in SEEDS:
  a+=micro(seed);(R/'micro.json').write_text(json.dumps(a,separators=(',',':'))+'\n');print('micro',seed,flush=True)
 for seed in SEEDS:
  b+=model(seed,data);(R/'training.json').write_text(json.dumps(b,separators=(',',':'))+'\n');print('model',seed,[(r['mode'],round(r['nll'],6),round(r['ns']/1e9,3)) for r in b[-4:]],flush=True)
 assert len(a)==40 and len(b)==20 and sum(len(r['ns']) for r in a)==480
if __name__=='__main__':main()
