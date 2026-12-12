"""Stage 21: shared sigmoid and fused pointwise first-order SwiGLU backward."""
import sys,pathlib,ctypes,subprocess,json,time,random,copy,os,platform,statistics as st
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'stage20'))
from experiment import LM,corpus,batches,evaluate,torch,nn,F,packed,Schedule,saved,threadpool_info
from torch.autograd.function import once_differentiable
MODES=('packed','selective','reuse_eager','reuse_fused','fused_recompute')
SEEDS=range(2101,2106);SHAPES=((256,96,192),(512,256,768));REPS=12;STEPS=80
FLAGS=['-std=c++17','-O3','-mavx2','-mfma','-ffp-contract=off','-shared','-fPIC']
lib=None
def build():
 global lib
 subprocess.run(['g++',*FLAGS,str(R/'fused.cpp'),'-o',str(R/'fused.so')],check=True)
 lib=ctypes.CDLL(str(R/'fused.so'))
 lib.activation.argtypes=[ctypes.c_void_p]*3+[ctypes.c_int]*2
 lib.derivative.argtypes=[ctypes.c_void_p]*5+[ctypes.c_int]*2
 lib.activation.restype=lib.derivative.restype=None
def ptr(x):
 assert x.device.type=='cpu' and x.dtype==torch.float32 and x.is_contiguous()
 return x.data_ptr()
class Reuse(torch.autograd.Function):
 @staticmethod
 def forward(ctx,x,w,d,mode):
  p=F.linear(x,w);g,u=p.chunk(2,-1);s=g.sigmoid().contiguous()
  ctx.mode=mode
  if mode=='reuse_eager':a=(g*s)*u
  else:
   a=torch.empty_like(s);lib.activation(ptr(p),ptr(s),ptr(a),*a.shape)
  if mode=='fused_recompute':ctx.save_for_backward(x,w,d,p,a)
  else:ctx.save_for_backward(x,w,d,p,a,s)
  return F.linear(a,d)
 @staticmethod
 @once_differentiable
 def backward(ctx,dy):
  x,w,d,p,a,*rest=ctx.saved_tensors;g,u=p.chunk(2,-1)
  s=rest[0] if rest else g.sigmoid().contiguous()
  dy=dy.contiguous();dd=dy.T@a;da=(dy@d).contiguous()
  if ctx.mode=='reuse_eager':dp=torch.cat([da*(u*s+a*(1-s)),da*(g*s)],-1)
  else:
   dp=torch.empty_like(p);lib.derivative(ptr(p),ptr(s),ptr(a),ptr(da),ptr(dp),*a.shape)
  return dp@w,dp.T@x,dd,None
def op(mode,x,w,d):
 if mode=='packed':return packed(x,w,d)
 if mode=='selective':return Schedule.apply(x,w,d,True)
 return Reuse.apply(x,w,d,mode)
class FF(nn.Module):
 def __init__(self,old,mode):
  super().__init__();self.mode=mode;self.w=nn.Parameter(torch.cat([old.gate.weight.detach(),old.up.weight.detach()]));self.d=nn.Parameter(old.down.weight.detach().clone())
 def forward(self,x):return op(self.mode,x.reshape(-1,x.shape[-1]),self.w,self.d).reshape(x.shape)
def comparison(a,b):
 x=a.detach().double();y=b.detach().double();err=x-y
 assert torch.isfinite(x).all() and torch.isfinite(y).all()
 return [float(err.abs().max()),float(err.norm()/y.norm().clamp_min(1e-12))]
def sample(seed,n,d,m,stress=1):
 gen=torch.Generator().manual_seed(seed)
 x=torch.randn(n,d,generator=gen).requires_grad_()
 w=(torch.randn(2*m,d,generator=gen)/d**.5*stress).requires_grad_()
 v=(torch.randn(d,m,generator=gen)/m**.5).requires_grad_()
 dy=torch.randn(n,d,generator=gen)/n**.5
 params=x,w,v
 def call(mode,mem=False):
  fn=lambda:op(mode,*params)
  y,b=saved(fn,(w,v)) if mem else (fn(),0)
  return y,torch.autograd.grad(y,params,dy),b
 return call
def audit(call,mode,ref):
 y,g,b=call(mode,True);y0,g0,_=ref
 errors=[comparison(y,y0)]+[comparison(a,z) for a,z in zip(g,g0)]
 assert max(e[1] for e in errors)<1e-5,(mode,errors)
 return b,errors
def micro(seed):
 rng=random.Random(seed);rows=[]
 for n,d,m in SHAPES:
  call=sample(seed,n,d,m);ref=call('packed');local={}
  for mode in MODES:
   b,e=audit(call,mode,ref);local[mode]=dict(seed=seed,n=n,d=d,m=m,mode=mode,saved_bytes=b,error=e,ns=[])
   for _ in range(3):call(mode)
  for _ in range(REPS):
   order=list(MODES);rng.shuffle(order)
   for mode in order:
    start=time.perf_counter_ns();call(mode);local[mode]['ns'].append(time.perf_counter_ns()-start)
  rows.extend(local.values())
 return rows
def model(seed,data):
 torch.manual_seed(seed);base=LM();tr=batches(data['train'],seed+10000,STEPS);test=batches(data['test'],21400,24)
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
  rows.append(dict(seed=seed,mode=mode,ns=time.perf_counter_ns()-start,saved_bytes=mem,nll=evaluate(m,test),curve=curve))
 return rows
def dump(name,obj):(R/name).write_text(json.dumps(obj,separators=(',',':'))+'\n')
def main():
 build();data,manifest,_=corpus();dump('manifest.json',manifest)
 dump('environment.json',dict(python=platform.python_version(),torch=torch.__version__,cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),clock='uncontrolled',dtype='float32',compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=FLAGS,threadpools=threadpool_info()))
 torch.manual_seed(21);p=[torch.randn(*s,dtype=torch.float64,requires_grad=True) for s in [(2,3),(8,3),(3,4)]]
 assert torch.autograd.gradcheck(lambda *a:op('reuse_eager',*a),p)
 a=[]
 for stress in (1,20,80):
  call=sample(2199,7,13,19,stress);ref=call('packed')
  for mode in MODES:
   b,e=audit(call,mode,ref);a.append(dict(stress=stress,mode=mode,error=e))
 dump('stress.json',a);print('stress passed',flush=True)
 a=[];b=[]
 for seed in SEEDS:
  a+=micro(seed);dump('micro.json',a);print('micro',seed,flush=True)
 for seed in SEEDS:
  b+=model(seed,data);dump('training.json',b);print('model',seed,[(r['mode'],round(r['nll'],6),round(r['ns']/1e9,3)) for r in b[-len(MODES):]],flush=True)
 assert len(a)==50 and len(b)==25 and sum(len(r['ns']) for r in a)==600
if __name__=='__main__':main()
