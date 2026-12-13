"""CPU AdamW single-pass streaming and batched dispatch. Run one seed per process."""
import sys,pathlib,ctypes,subprocess,json,time,random,copy,os,platform,math,statistics as st
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'stage22'))
from bench import make,loss,corpus,batches,evaluate,torch,threadpool_info
MODES=('loop','foreach','fused','stream_single','stream_batch')
FLAGS=['-std=c++17','-O3','-mavx2','-mfma','-fno-math-errno','-ffp-contract=off','-shared','-fPIC']
class Item(ctypes.Structure):
 _fields_=[(k,ctypes.c_void_p) for k in ('w','m','v','g')]+[('n',ctypes.c_int64)]+[(k,ctypes.c_float) for k in ('step','invbc2','decay')]
def build():
 subprocess.run(['g++',*FLAGS,str(R/'stream.cpp'),'-o',str(R/'stream.so')],check=True)
 lib=ctypes.CDLL(str(R/'stream.so'));lib.stream_adamw.argtypes=[ctypes.POINTER(Item),ctypes.c_int];lib.stream_adamw.restype=None;return lib
class Stream:
 def __init__(self,ps,mode,lib):
  self.ps=list(ps);self.mode=mode;self.lib=lib;self.lr=.002;self.state={p:dict(exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p),step=0) for p in self.ps};self.items=(Item*len(self.ps))()
  assert all(p.dtype==torch.float32 and p.device.type=='cpu' and p.is_contiguous() for p in self.ps)
 @torch.no_grad()
 def step(self):
  n=0;active=[];lr=self.lr;coeff={}
  for p in self.ps:
   if p.grad is None:continue
   g=p.grad;assert g.dtype==p.dtype and g.device==p.device and g.is_contiguous() and g.shape==p.shape
   s=self.state[p];s['step']+=1;t=s['step']
   if t not in coeff:coeff[t]=(lr/(1-.9**t),1/math.sqrt(1-.999**t),1-lr*.01)
   a=self.items[n];a.w=p.data_ptr();a.m=s['exp_avg'].data_ptr();a.v=s['exp_avg_sq'].data_ptr();a.g=g.data_ptr();a.n=p.numel();a.step,a.invbc2,a.decay=coeff[t];active.append(p);n+=1
   if self.mode=='stream_single':self.lib.stream_adamw(ctypes.pointer(a),1)
  if self.mode=='stream_batch' and n:self.lib.stream_adamw(self.items,n)
  if active:torch.autograd.graph.increment_version(active)
 def zero_grad(self):
  for p in self.ps:p.grad=None
 def set_lr(self,lr):self.lr=lr
class Standard:
 def __init__(self,ps,mode,lib):
  self.ps=list(ps);self.opt=torch.optim.AdamW(self.ps,lr=.002,weight_decay=.01,foreach=mode=='foreach',fused=mode=='fused');self.state=self.opt.state
  # Preallocate equivalent zero states for every mode outside measured region.
  for p in self.ps:self.state[p].update(step=torch.tensor(0.,dtype=torch.float32),exp_avg=torch.zeros_like(p),exp_avg_sq=torch.zeros_like(p))
 def step(self):self.opt.step()
 def zero_grad(self):self.opt.zero_grad(set_to_none=True)
 def set_lr(self,lr):self.opt.param_groups[0]['lr']=lr
def opt(ps,mode,lib):return Stream(ps,mode,lib) if mode.startswith('stream') else Standard(ps,mode,lib)
def compare(x,y):
 x=x.detach().double();y=y.detach().double();assert torch.isfinite(x).all() and torch.isfinite(y).all();d=x-y
 return [float(d.abs().max()),float(d.norm()/y.norm().clamp_min(1e-30))]
def audit(seed,lib):
 gen=torch.Generator().manual_seed(seed);base=[torch.randn(n,generator=gen) for n in (1,7,33,257,1031)];ps={k:[torch.nn.Parameter(x.clone()) for x in base] for k in MODES};ops={k:opt(ps[k],k,lib) for k in MODES};ref=[x.double().clone() for x in base];m=[torch.zeros_like(x) for x in ref];v=[torch.zeros_like(x) for x in ref];counts=[0]*len(base);errors={k:[0.,0.,0.,0.] for k in MODES}
 for t in range(40):
  gs=[torch.randn(x.shape,generator=gen)*[0.,1e-10,1e-3,1.,100.][(t+j)%5] if (t+j)%7 else None for j,x in enumerate(base)];lr=.002*(1-.5*t/40)
  for j,g in enumerate(gs):
   if g is None:continue
   counts[j]+=1;c=counts[j];g=g.double();m[j]=.9*m[j]+.1*g;v[j]=.999*v[j]+.001*g.square();ref[j]=ref[j]*(1-lr*.01)-lr/(1-.9**c)*m[j]/(v[j].sqrt()/math.sqrt(1-.999**c)+1e-8)
  for k in MODES:
   o=ops[k];o.set_lr(lr);snap={j:(p.detach().clone(),o.state[p]['exp_avg'].clone(),o.state[p]['exp_avg_sq'].clone(),int(o.state[p]['step'])) for j,p in enumerate(ps[k]) if gs[j] is None}
   for p,g in zip(ps[k],gs):p.grad=g
   o.step()
   for j,p in enumerate(ps[k]):
    s=o.state[p];assert int(s['step'])==counts[j]
    if j in snap:
     w,mm,vv,c=snap[j];assert torch.equal(p,w) and torch.equal(s['exp_avg'],mm) and torch.equal(s['exp_avg_sq'],vv) and int(s['step'])==c
    a,b=compare(p,ref[j]);_,c=compare(s['exp_avg'],m[j]);_,d=compare(s['exp_avg_sq'],v[j]);errors[k]=[max(x,y) for x,y in zip(errors[k],[a,b,c,d])]
 assert all(e[0]<2e-5 and max(e[1:])<1e-4 for e in errors.values()),errors
 return dict(seed=seed,errors=errors,steps=40,missing_grad_unchanged=True,counts=counts)
def micro(seed,lib,shapes,name):
 gen=torch.Generator().manual_seed(seed);base=[torch.randn(s,generator=gen)*.02 for s in shapes];gs=[torch.randn(x.shape,generator=gen)*.01 for x in base];ps={k:[torch.nn.Parameter(x.clone()) for x in base] for k in MODES};ops={k:opt(ps[k],k,lib) for k in MODES};times={k:[] for k in MODES}
 for k in MODES:
  for p,g in zip(ps[k],gs):p.grad=g
  for _ in range(4):ops[k].step()
 rng=random.Random(seed)
 for _ in range(20):
  order=list(MODES);rng.shuffle(order)
  for k in order:
   t=time.perf_counter_ns();ops[k].step();times[k].append(time.perf_counter_ns()-t)
 err={k:max(compare(p,q)[0] for p,q in zip(ps[k],ps['fused'])) for k in MODES};assert max(err.values())<2e-5,err
 return dict(seed=seed,shape=name,parameters=sum(x.numel() for x in base),tensors=len(base),ns=times,max_weight_abs=err)
def training(seed,lib,data):
 m=make(seed);bs=batches(data['train'],seed+10000,80);test=batches(data['test'],25400,24);order=list(MODES);random.Random(seed+41).shuffle(order);rows=[]
 for mode in order:
  z=copy.deepcopy(m);z.train();o=opt(z.parameters(),mode,lib);curve=[];step_ns=[];start=time.perf_counter_ns()
  for i,(x,y) in enumerate(bs):
   o.set_lr(.002*(1-.5*i/len(bs)));o.zero_grad();l=loss(z,x,y);l.backward();torch.nn.utils.clip_grad_norm_(z.parameters(),1.,foreach=True)
   t=time.perf_counter_ns();o.step();step_ns.append(time.perf_counter_ns()-t)
   if (i+1)%10==0:curve.append(float(l.detach()))
  ns=time.perf_counter_ns()-start;assert all(int(o.state[p]['step'])==80 for p in z.parameters());nll=evaluate(z,test)
  rows.append(dict(seed=seed,mode=mode,ns=ns,step_ns=step_ns,nll=nll,curve=curve));print(seed,mode,nll,ns/1e9,flush=True)
 return rows
def main():
 seed=int(sys.argv[1]);assert seed in range(2501,2506);lib=build();data,manifest,_=corpus();model=make(seed);shapes=[tuple(p.shape) for p in model.parameters()];assert sum(p.numel() for p in model.parameters())==446112
 env=dict(cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),python=platform.python_version(),torch=torch.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),clock='uncontrolled',flags=FLAGS,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],item_size=ctypes.sizeof(Item),threadpools=threadpool_info());assert len(env['affinity'])==env['threads']==1
 result=dict(seed=seed,environment=env,manifest=manifest,audit=audit(seed,lib),micro=[micro(seed,lib,shapes,'model'),micro(seed,lib,[(65536,)]*64,'4M')],training=training(seed,lib,data));(R/f'seed_{seed}.json').write_text(json.dumps(result,separators=(',',':'))+'\n')
if __name__=='__main__':main()
