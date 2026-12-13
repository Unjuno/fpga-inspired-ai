"""Resume a complete seed from original initialization; no change to registered model or update policy."""
import runpy,sys,pathlib,json
from collections import Counter
R=pathlib.Path(__file__).resolve().parent
ns=runpy.run_path(str(R/'bench.py')); globals().update({k:v for k,v in ns.items() if not k.startswith('__')})
seed=int(sys.argv[1]);assert seed in range(2401,2406)
data,manifest,_=corpus();m=make(seed);assert sum(p.numel() for p in m.parameters())==446112
train(m,batches(data['train'],seed+10000,280),'dense',seed,280)
bs=batches(data['train'],seed+20000,180);test=batches(data['test'],24400,24)
modes=list(MODES);random.Random(seed+41).shuffle(modes);rows=[]
for mode in modes:
 z=copy.deepcopy(m);r=run(z,bs,mode,seed);r.update(seed=seed,mode=mode,nll=evaluate(z,test));rows.append(r)
 assert len(r['trace'])==180 and r['counts']==[r['trace'].count(j) for j in range(3)]
 print(seed,mode,r['nll'],r['seconds'],r['counts'],flush=True)
(R/f'seed_{seed}.json').write_text(json.dumps(rows))
(R/'manifest.json').write_text(json.dumps(manifest))
(R/'environment.json').write_text(json.dumps(dict(cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),python=platform.python_version(),torch=torch.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=torch.get_num_threads(),clock='uncontrolled')))
