"""Stage33R independent shape transfer of static saved-storage estimates."""
import os,sys,pathlib,importlib.util,json,time,random,gc,ctypes,platform,hashlib
R=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('stage31',R/'stage31_bench.py');s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
b,T=s.b,s.T;arch=sys.modules['run']
WORK={'A':(96,12,96),'B':(144,16,192),'C':(192,10,64),'D':(96,9,128),'E':(96,18,64),'F':(144,12,96)}
DEV=34101;TEST=(34102,34103,34104);STEPS=12
MODES=('full','m1','m2','m4','m8','m4s','checkpoint')
def dump(p,x):s.dump(p,x)
def cfg(k,mode):
 B=WORK[k][1];return (B,'checkpoint') if mode=='checkpoint' else (4,'selective') if mode=='m4s' else (B if mode=='full' else int(mode[1:]),'eager')
def make(k,seed,route):
 d,B,t=WORK[k];arch.D=d;arch.H=d//24;arch.G=arch.H//2;arch.DH=24;arch.M=2*d
 m=s.model(seed,'eager') if d==96 else b.make(seed)
 assert sum(p.numel() for p in m.parameters())==27*d*d+2055*d
 if route=='checkpoint':m.blocks=b.nn.ModuleList([s.CP(z) for z in m.blocks])
 if route=='selective':
  for z in m.blocks:z.ff=b.FF(z.ff)
 return m
def prepare():
 data,manifest=s.s.corpus();dump(R/'manifest.json',manifest)
 for k,(d,B,t) in WORK.items():
  for seed in (DEV,*TEST):T.save(b.batches(data['train'],seed+20000,STEPS,B=B,T=t),R/f'input_{k}_{seed}.pt')
 T.save(b.batches(data['test'],34400,4),R/'test.pt')
 order={'anchors':[],'dev_rest':[],'test':[]}
 for k in WORK:
  for seed in (DEV,*TEST):
   names=list(MODES);random.Random(seed+ord(k)).shuffle(names)
   for mode in names:order['anchors' if seed==DEV and mode in ('m1','full') else 'dev_rest' if seed==DEV else 'test'].append([k,seed,mode])
 dump(R/'order.json',order)
def run(k,seed,mode):
 assert k in WORK and seed in (DEV,*TEST) and mode in MODES
 assert len(os.sched_getaffinity(0))==T.get_num_threads()==1
 d,B,t=WORK[k];mb,route=cfg(k,mode);bs=T.load(R/f'input_{k}_{seed}.pt',weights_only=True);test=T.load(R/'test.pt',weights_only=True)
 m=make(k,seed,route);m.train();opt=T.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01,fused=True)
 gc.collect();ctypes.CDLL(None).malloc_trim(0);pathlib.Path('/proc/self/clear_refs').write_text('5\n');before=s.rss();assert before['VmHWM']>=before['VmRSS']
 times=[];curve=[];peaks=[]
 for i,(x,y) in enumerate(bs):
  start=time.perf_counter_ns();opt.zero_grad(set_to_none=True);opt.param_groups[0]['lr']=.002*(1-.5*i/STEPS);z,_=s.backward(m,x,y,mb);T.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=True);opt.step();times.append(time.perf_counter_ns()-start);curve.append(z);peaks.append(s.rss()['VmHWM'])
 after=s.rss();assert len(times)==STEPS and all(int(opt.state[p]['step'])==STEPS for p in m.parameters())
 nll=b.evaluate(m,test);assert T.isfinite(T.tensor(nll))
 # Save named parameters and optimizer moments in stable traversal order for offline paired audit.
 weights=T.cat([p.detach().flatten() for p in m.parameters()]);mom1=T.cat([opt.state[p]['exp_avg'].flatten() for p in m.parameters()]);mom2=T.cat([opt.state[p]['exp_avg_sq'].flatten() for p in m.parameters()]);assert all(T.isfinite(x).all() for x in (weights,mom1,mom2))
 # Persist all final states after RSS capture, for separate paired audit.
 state=R/f'state_{k}_{seed}_{mode}.pt';T.save(dict(weights=weights,m1=mom1,m2=mom2),state)
 state_sha=hashlib.sha256(state.read_bytes()).hexdigest()
 del opt,m,weights,mom1,mom2;gc.collect();ref=make(k,seed,'eager');alt=make(k,seed,route);x,y=bs[0];l0,_=s.backward(ref,x,y,B);l1,mem=s.backward(alt,x,y,mb,True)
 g0=T.cat([p.grad.flatten().double() for p in ref.parameters()]);g1=T.cat([p.grad.flatten().double() for p in alt.parameters()]);err=g1-g0;rel=float(err.norm()/g0.norm().clamp_min(1e-12));absolute=float(err.abs().max());assert rel<1e-5 and abs(l0-l1)<1e-5
 out=dict(workload=k,width=d,batch=B,seq=t,seed=seed,mode=mode,microbatch=mb,route=route,parameters=sum(p.numel() for p in ref.parameters()),ns=times,peaks=peaks,curve=curve,nll=nll,before=before,after=after,saved_bytes=mem,grad_rel=rel,grad_abs=absolute,loss_abs=abs(l0-l1),steps=STEPS,tokens=STEPS*B*t,input_backing_bytes=x.untyped_storage().nbytes(),state_sha256=state_sha,environment=dict(cpu=next(x.split(':',1)[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')),torch=T.__version__,python=platform.python_version(),affinity=sorted(os.sched_getaffinity(0)),threads=T.get_num_threads(),clock='uncontrolled'))
 dump(R/f'run_{k}_{seed}_{mode}.json',out);print(k,seed,mode,round(sum(times)/1e9,4),after['VmHWM'],round(nll,7),rel,flush=True)
if __name__=='__main__':
 if sys.argv[1]=='prepare':prepare()
 else:run(sys.argv[1],int(sys.argv[2]),sys.argv[3])
