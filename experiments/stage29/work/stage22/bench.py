"""Stage 22: periodic FFN weight-gradient gating; CPU FP32."""
import pathlib,sys,copy,time,random,json,platform,os,hashlib,statistics as st
R=pathlib.Path(__file__).resolve().parent
sys.path.insert(0,str(R.parent/'stage18'))
from run import LM,corpus,batches,evaluate,lin,torch,nn,F,threadpool_info,D,M,L,V
SEEDS=range(2201,2206); PRE=280; STEPS=180
MODES=('dense','rotate1','postmask1','rotate2','static1','dense165')

def dump(name,obj):
 (R/name).write_text(json.dumps(obj,separators=(',',':'))+'\n')
def make(seed):
 torch.manual_seed(seed);m=LM()
 for b in m.blocks:
  a=b.att;a.pack=lin(torch.cat([a.q.weight,a.k.weight,a.v.weight]));a.q=a.k=a.v=None;a.route='native'
  f=b.ff;f.pack=lin(torch.cat([f.gate.weight,f.up.weight]));f.gate=f.up=None
 return m

def groups(m):return [list(b.ff.parameters()) for b in m.blocks]
def active(mode,i,seed):
 if mode in ('dense','dense165'):return (0,1,2)
 j=(i+seed)%3
 if mode in ('rotate1','postmask1'):return (j,)
 if mode=='rotate2':return tuple(k for k in range(3) if k!=j)
 if mode=='static1':return (seed%3,)
 raise ValueError(mode)
def loss(m,x,y):return F.cross_entropy(m(x).flatten(0,1),y.flatten())
def optimizer(m):return torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
def step(m,opt,gg,x,y,mode,i,seed,horizon):
 opt.zero_grad(set_to_none=True);a=active(mode,i,seed)
 for k,g in enumerate(gg):
  for p in g:p.requires_grad_(mode=='postmask1' or k in a)
 opt.param_groups[0]['lr']=.002*(1-.5*i/horizon)
 z=loss(m,x,y);z.backward()
 if mode=='postmask1':
  for k,g in enumerate(gg):
   if k not in a:
    for p in g:p.grad=None
 torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True);opt.step()
 return z.detach()
def train(m,bs,mode,seed,horizon):
 m.train();opt=optimizer(m);gg=groups(m);curve=[];dur=[];losses=[];start=time.perf_counter_ns()
 for i,(x,y) in enumerate(bs):
  losses.append(step(m,opt,gg,x,y,mode,i,seed,horizon))
  if (i+1)%15==0 or i+1==len(bs):
   dur.append(time.perf_counter_ns()-start);curve.append(float(torch.stack(losses).mean()));losses=[];start=time.perf_counter_ns()
 counts=[[int(opt.state[p]['step']) if p in opt.state else 0 for p in g] for g in gg]
 expected=[sum(k in active(mode,i,seed) for i in range(len(bs))) for k in range(3)]
 assert all(c==[e,e] for c,e in zip(counts,expected)),(mode,counts,expected)
 for p in m.parameters():p.requires_grad_(True)
 return dict(ns=sum(dur),block_ns=dur,curve=curve,ff_updates=expected,steps=len(bs))

def audit(seed,m,xy):
 x,y=xy;ref=copy.deepcopy(m);gated=copy.deepcopy(m);g=groups(gated);active_ids=active('rotate1',0,seed)
 for k,ps in enumerate(g):
  for p in ps:p.requires_grad_(k in active_ids)
 a=loss(ref,x,y);b=loss(gated,x,y);a.backward();b.backward()
 err=0.;rel=0.;missing=0
 for (n,p),(n2,q) in zip(ref.named_parameters(),gated.named_parameters()):
  assert n==n2
  if q.requires_grad:
   assert q.grad is not None and torch.isfinite(q.grad).all();e=(p.grad-q.grad).double();err=max(err,float(e.abs().max()));rel=max(rel,float(e.norm()/p.grad.double().norm().clamp_min(1e-12)))
  else:assert q.grad is None and p.grad is not None;missing+=1
 assert missing==4 and float(a.detach())==float(b.detach()) and rel<1e-5
 # Check after an active then inactive step: both weights and optimizer state remain unchanged.
 opt=optimizer(gated);step(gated,opt,g,x,y,'rotate1',0,seed,STEPS);k=active_ids[0];snap=[(p.detach().clone(),{n:t.clone() for n,t in opt.state[p].items()}) for p in g[k]]
 step(gated,opt,g,x,y,'rotate1',1,seed,STEPS)
 assert all(torch.equal(p,w) and all(torch.equal(opt.state[p][n],t) for n,t in s.items()) for p,(w,s) in zip(g[k],snap))
 return dict(seed=seed,loss_error=float((a-b).detach().abs()),max_grad_abs=err,max_grad_rel=rel,missing_weight_grad=missing,frozen_state_unchanged=True)

def micro(seed):
 g=torch.Generator().manual_seed(seed);rng=random.Random(seed);n,d,m=512,256,768
 x=torch.randn(n,d,generator=g).requires_grad_();w=(torch.randn(2*m,d,generator=g)/d**.5).requires_grad_();v=(torch.randn(d,m,generator=g)/m**.5).requires_grad_();dy=torch.randn(n,d,generator=g)
 def call(frozen):
  w.requires_grad_(not frozen);v.requires_grad_(not frozen);a,b=F.linear(x,w).chunk(2,-1);z=F.linear(F.silu(a)*b,v)
  return torch.autograd.grad(z,(x,) if frozen else (x,w,v),dy)[0]
 e=float((call(False)-call(True)).abs().max());assert e<1e-5
 vals={'full':[],'frozen':[]}
 for k in vals:
  for _ in range(4):call(k=='frozen')
 for _ in range(20):
  order=list(vals);rng.shuffle(order)
  for k in order:
   t=time.perf_counter_ns();call(k=='frozen');vals[k].append(time.perf_counter_ns()-t)
 from torch.profiler import profile,ProfilerActivity
 counts={}
 for k in vals:
  with profile(activities=[ProfilerActivity.CPU]) as p:call(k=='frozen')
  counts[k]=sum(r.count for r in p.key_averages() if r.key=='aten::mm')
 assert counts['full']-counts['frozen']==2,counts
 return dict(seed=seed,ns=vals,mm_calls=counts,max_input_grad_abs=e)

def main():
 data,manifest,_=corpus();dump('manifest.json',manifest)
 dump('environment.json',dict(python=platform.python_version(),torch=torch.__version__,cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),clock='uncontrolled',dtype='float32',optimizer='AdamW fused=True',threadpools=threadpool_info(),stage18_sha256=hashlib.sha256((R.parent/'stage18'/'run.py').read_bytes()).hexdigest()))
 test=batches(data['test'],22400,24);rows=[];aud=[];mic=[];pre=[]
 for seed in SEEDS:
  mic.append(micro(seed));dump('micro.json',mic);m=make(seed);assert sum(p.numel() for p in m.parameters())==446112
  tr=batches(data['train'],seed+10000,PRE);ft=batches(data['train'],seed+20000,STEPS)
  p=train(m,tr,'dense',seed,PRE);pre.append(dict(seed=seed,nll=evaluate(m,test),**p));dump('pretrain.json',pre)
  aud.append(audit(seed,m,ft[0]));dump('audit.json',aud);order=list(MODES);random.Random(seed+41).shuffle(order);states={}
  for mode in order:
   z=copy.deepcopy(m);r=train(z,ft[:165] if mode=='dense165' else ft,mode,seed,STEPS);r.update(seed=seed,mode=mode,nll=evaluate(z,test));rows.append(r);dump('training.json',rows);print(seed,mode,round(r['nll'],6),round(r['ns']/1e9,3),flush=True)
   if mode in ('rotate1','postmask1'):states[mode]={n:p.detach().clone() for n,p in z.named_parameters()}
  e=max(float((states['rotate1'][n]-p).abs().max()) for n,p in states['postmask1'].items());aud[-1]['mask_vs_gate_weight_max']=e;assert e<1e-5;dump('audit.json',aud)
 assert len(rows)==30 and len(aud)==5 and len(mic)==5
if __name__=='__main__':main()
