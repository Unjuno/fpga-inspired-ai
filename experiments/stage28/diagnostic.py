"""Follow-up timing diagnostic, distinct from the preregistered adaptation trial."""
import importlib.util,pathlib,time,copy,random,ctypes,platform,os
spec=importlib.util.spec_from_file_location('stage28_bench',pathlib.Path(__file__).with_name('bench.py'))
b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
base,arch,R,T,WIDTHS=b.base,b.arch,b.R,b.T,b.WIDTHS
MODES=('000','001','100','101');SEEDS=(2851,2852,2853);WARM=3;REPS=12

def main():
 lib=ctypes.CDLL(str(R.parent/'stage25'/'stream.so'));lib.stream_adamw.argtypes=[ctypes.POINTER(base.adam.Item),ctypes.c_int];lib.stream_adamw.restype=None
 data,manifest,_=base.corpus();out=[]
 assert len(os.sched_getaffinity(0))==T.get_num_threads()==1
 for d in WIDTHS:
  arch.D=d;arch.H=d//24;arch.G=arch.H//2;arch.DH=24;arch.M=2*d
  for seed in SEEDS:
   m=base.make(seed);bs=base.batches(data['train'],seed+10000,WARM+REPS);rng=random.Random(seed);models={k:copy.deepcopy(m) for k in MODES}
   ops={k:base.adam.opt(z.parameters(),'stream_batch' if k[-1]=='1' else 'fused',lib) for k,z in models.items()};gg={k:base.groups(z) for k,z in models.items()};rows=[]
   for i,(x,y) in enumerate(bs):
    order=list(MODES);rng.shuffle(order)
    for k in order:
     o=ops[k];z=models[k];t=time.perf_counter_ns();base.set_gate(gg[k],int(k[0]),i,seed);o.set_lr(.002*(1-.5*i/len(bs)));o.zero_grad();l=base.loss(z,x,y);l.backward();T.nn.utils.clip_grad_norm_(z.parameters(),1.,foreach=True)
     a=time.perf_counter_ns();o.step();b=time.perf_counter_ns()
     if i>=WARM:rows.append(dict(width=d,seed=seed,mode=k,rep=i-WARM,ns=b-t,optimizer_ns=b-a))
   assert len(rows)==len(MODES)*REPS
   out+=rows;print(d,seed,'complete',flush=True)
 base.dump(R/'diagnostic.json',dict(environment=dict(cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),affinity=sorted(os.sched_getaffinity(0)),threads=T.get_num_threads(),python=platform.python_version(),torch=T.__version__,clock='uncontrolled'),manifest=manifest,timings=out))
if __name__=='__main__':main()
