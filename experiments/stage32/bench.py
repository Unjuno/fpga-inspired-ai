"""Stage 32: isolated memory-cap selection across batch/width workloads."""
import os,sys,pathlib,importlib.util,json,time,random,gc,ctypes,platform,statistics as st,hashlib
R=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('stage31',R/'stage31_bench.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
b,T=s.b,s.T
arch=sys.modules['run']
WORK={'w96b16':(96,16),'w96b32':(96,32),'w192b16':(192,16)}
DEV=(3201,3202);TEST=(3203,3204,3205);STEPS=6;SEQ=128
GUARD=8*1024**2
CAPS=(.90,.85)

def modes(k):
 B=WORK[k][1]
 return {**{f'm{m}':(m,'eager') for m in (1,2,4,8,16,32) if m<=B},'checkpoint':(B,'checkpoint'),'m4s':(4,'selective')}
def dump(p,x):s.dump(p,x)
def model(k,seed,route):
 d,B=WORK[k];arch.D=d;arch.H=d//24;arch.G=arch.H//2;arch.DH=24;arch.M=2*d
 m=s.model(seed,'eager') if d==96 else b.make(seed)
 assert sum(p.numel() for p in m.parameters())==27*d*d+2055*d
 if route=='checkpoint':m.blocks=b.nn.ModuleList([s.CP(z) for z in m.blocks])
 if route=='selective':
  for z in m.blocks:z.ff=b.FF(z.ff)
 return m

def prepare():
 data,manifest=s.s.corpus();dump(R/'manifest32.json',manifest)
 for k,(d,B) in WORK.items():
  for seed in DEV+TEST:T.save(b.batches(data['train'],seed+20000,STEPS,B=B,T=SEQ),R/f'input_{k}_{seed}.pt')
 T.save(b.batches(data['test'],32400,12),R/'test32.pt')
 order={}
 for part,seeds in [('dev',DEV),('test',TEST)]:
  order[part]=[]
  for k in WORK:
   for seed in seeds:
    names=list(modes(k));random.Random(seed+int(k.split('b')[1])+WORK[k][0]).shuffle(names);order[part].extend([[k,seed,n] for n in names])
 dump(R/'order32.json',order)

def run(k,seed,mode):
 assert k in WORK and seed in DEV+TEST and mode in modes(k)
 assert len(os.sched_getaffinity(0))==T.get_num_threads()==1
 d,B=WORK[k];mb,route=modes(k)[mode];bs=T.load(R/f'input_{k}_{seed}.pt',weights_only=True);test=T.load(R/'test32.pt',weights_only=True)
 m=model(k,seed,route);m.train();opt=T.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
 gc.collect();ctypes.CDLL(None).malloc_trim(0);pathlib.Path('/proc/self/clear_refs').write_text('5\n');before=s.rss();assert before['VmHWM']>=before['VmRSS']
 times=[];curve=[]
 for i,(x,y) in enumerate(bs):
  t=time.perf_counter_ns();opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=.002*(1-.5*i/STEPS);z,_=s.backward(m,x,y,mb);T.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True);opt.step();times.append(time.perf_counter_ns()-t);curve.append(z)
 after=s.rss();assert len(times)==STEPS and all(int(opt.state[p]['step'])==STEPS for p in m.parameters())
 nll=b.evaluate(m,test);assert T.isfinite(T.tensor(nll))
 del opt,m;gc.collect();ref=model(k,seed,'eager');alt=model(k,seed,route);x,y=bs[0];l0,_=s.backward(ref,x,y,B);l1,mem=s.backward(alt,x,y,mb,True)
 g0=T.cat([p.grad.flatten().double() for p in ref.parameters()]);g1=T.cat([p.grad.flatten().double() for p in alt.parameters()]);err=g1-g0
 rel=float(err.norm()/g0.norm().clamp_min(1e-12));absolute=float(err.abs().max());assert rel<1e-5 and abs(l0-l1)<1e-5
 out=dict(workload=k,seed=seed,mode=mode,microbatch=mb,route=route,parameters=sum(p.numel() for p in ref.parameters()),ns=times,curve=curve,nll=nll,before=before,after=after,saved_bytes=mem,grad_rel=rel,grad_abs=absolute,loss_abs=abs(l0-l1),steps=STEPS,tokens=STEPS*B*SEQ,environment=dict(cpu=next(x.split(':',1)[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')),torch=T.__version__,python=platform.python_version(),affinity=sorted(os.sched_getaffinity(0)),threads=T.get_num_threads(),clock='uncontrolled'))
 dump(R/f'run_{k}_{seed}_{mode}.json',out);print(k,seed,mode,round(sum(times)/1e9,4),after['VmHWM'],round(nll,7),rel,flush=True)

def records(k,seeds):
 return {(seed,m):json.loads((R/f'run_{k}_{seed}_{m}.json').read_text()) for seed in seeds for m in modes(k)}
def select():
 plans=[];start=time.perf_counter_ns()
 for k,(d,B) in WORK.items():
  a=records(k,DEV);ref=f'm{B}'
  for fraction in CAPS:
   cap=int(st.median(a[seed,ref]['after']['VmHWM'] for seed in DEV)*fraction)
   feasible=[]
   for m in modes(k):
    rows=[a[seed,m] for seed in DEV]
    if max(r['after']['VmHWM'] for r in rows)+GUARD<=cap and all(abs(r['nll']-a[r['seed'],ref]['nll'])<=.005 for r in rows):feasible.append(m)
   choice=min(feasible,key=lambda m:(st.median(sum(a[seed,m]['ns']) for seed in DEV),m)) if feasible else None
   plans.append(dict(workload=k,fraction=fraction,cap=cap,choice=choice,feasible=feasible))
 dump(R/'selection32.json',dict(plans=plans,selection_ns=time.perf_counter_ns()-start))
 print(json.dumps(plans),flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 elif sys.argv[1]=='select':select()
 else:run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
