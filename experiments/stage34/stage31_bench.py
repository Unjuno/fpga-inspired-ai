"""Stage 31: time multiplexing of activation memory at fixed effective batch."""
import os,sys,pathlib,importlib.util,json,time,random,gc,ctypes,platform
R=pathlib.Path(__file__).resolve().parent
D=pathlib.Path(os.environ.get('STAGE29_REPRO',str(R/'reproduction')))
spec=importlib.util.spec_from_file_location('stage29',D/'bench.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
b=s.b;T=b.torch;F=b.F
from torch.utils.checkpoint import checkpoint
SEEDS=tuple(range(3101,3106));STEPS=24;B=16;SEQ=128
MODES={'dense':(16,'eager'),'selective':(16,'selective'),'checkpoint':(16,'checkpoint'),'micro4':(4,'eager'),'micro4_selective':(4,'selective')}
def dump(path,x):path.write_text(json.dumps(x,separators=(',',':'))+'\n')
class CP(b.nn.Module):
 def __init__(self,block):super().__init__();self.block=block
 def forward(self,x,cache=None,offset=0):
  assert cache is None and offset==0
  return checkpoint(self.block,x,use_reentrant=False,preserve_rng_state=False)
def model(seed,route):
 _,m=s.pack_checkpoint(seed)
 if route=='selective':
  for block in m.blocks:block.ff=b.FF(block.ff)
 elif route=='checkpoint':m.blocks=b.nn.ModuleList([CP(block) for block in m.blocks])
 assert sum(p.numel() for p in m.parameters())==446112
 return m

def backward(m,x,y,mb,measure=False):
 losses=[];sizes=[]
 for i in range(0,len(x),mb):
  a,c=x[i:i+mb],y[i:i+mb]
  fn=lambda:F.cross_entropy(m(a).flatten(0,1),c.reshape(-1),reduction='sum')/y.numel()
  if measure:z,n=b.saved(fn,m.parameters());sizes.append(n)
  else:z=fn()
  z.backward();losses.append(z.detach())
 return float(T.stack(losses).sum()),sizes

def rss():
 d={x.split(':')[0]:int(x.split()[1])*1024 for x in pathlib.Path('/proc/self/status').read_text().splitlines() if x.startswith(('VmHWM:','VmRSS:'))}
 return d

def prepare():
 data,manifest=s.corpus();dump(R/'manifest.json',manifest)
 for seed in SEEDS:T.save(b.batches(data['train'],seed+20000,STEPS,B=B,T=SEQ),R/f'batches_{seed}.pt')
 T.save(b.batches(data['test'],31400,24),R/'test.pt')
 order=[]
 for seed in SEEDS:
  modes=list(MODES);random.Random(seed+41).shuffle(modes);order.extend([[seed,k] for k in modes])
 dump(R/'order.json',order)

def run(seed,mode):
 assert seed in SEEDS and mode in MODES and len(os.sched_getaffinity(0))==T.get_num_threads()==1
 mb,route=MODES[mode];bs=T.load(R/f'batches_{seed}.pt',weights_only=True);test=T.load(R/'test.pt',weights_only=True)
 m=model(seed,route);m.train();opt=T.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
 gc.collect();ctypes.CDLL(None).malloc_trim(0);pathlib.Path('/proc/self/clear_refs').write_text('5\n');before=rss();assert before['VmHWM']>=before['VmRSS']
 times=[];curve=[]
 for i,(x,y) in enumerate(bs):
  t=time.perf_counter_ns();opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=.002*(1-.5*i/STEPS);z,_=backward(m,x,y,mb);T.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True);opt.step();times.append(time.perf_counter_ns()-t);curve.append(z)
 after=rss();assert len(times)==STEPS and all(int(opt.state[p]['step'])==STEPS for p in m.parameters())
 nll=b.evaluate(m,test);assert T.isfinite(T.tensor(nll))
 del opt,m;gc.collect()
 ref=model(seed,'eager');alt=model(seed,route);x,y=bs[0];l0,_=backward(ref,x,y,B);l1,mem=backward(alt,x,y,mb,True)
 g0=T.cat([p.grad.flatten().double() for p in ref.parameters()]);g1=T.cat([p.grad.flatten().double() for p in alt.parameters()]);err=g1-g0
 rel=float(err.norm()/g0.norm().clamp_min(1e-12));absolute=float(err.abs().max());assert rel<1e-5 and abs(l0-l1)<1e-5
 out=dict(seed=seed,mode=mode,microbatch=mb,route=route,ns=times,curve=curve,nll=nll,before=before,after=after,saved_bytes=mem,grad_rel=rel,grad_abs=absolute,loss_abs=abs(l0-l1),steps=STEPS,tokens=STEPS*B*SEQ,environment=dict(cpu=next(x.split(':',1)[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')),torch=T.__version__,python=platform.python_version(),affinity=sorted(os.sched_getaffinity(0)),threads=T.get_num_threads(),clock='uncontrolled'))
 dump(R/f'result_{seed}_{mode}.json',out);print(seed,mode,round(sum(times)/1e9,3),after['VmHWM'],round(nll,7),rel,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:run(int(sys.argv[1]),sys.argv[2])
