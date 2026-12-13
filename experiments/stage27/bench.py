"""Stage 27: validation-only, constrained design-space selection."""
import pathlib, sys, importlib.util, copy, random, time, json, csv, statistics as st, os, platform, ctypes, subprocess
R=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('design26',R.parent/'stage26'/'bench.py')
s=importlib.util.module_from_spec(spec);spec.loader.exec_module(s)
SEEDS=range(2701,2707);MODES=s.MODES;PROFILES={'tight':(.005,0.),'speed':(.05,0.),'balanced':(.05,6.),'memory':(.05,10.)}
PILOT=12

def static_policy():
 with (R.parent/'stage26'/'paired.csv').open() as f:old=list(csv.DictReader(f))
 assert len(old)==45 and len({(x['seed'],x['mode']) for x in old})==45
 result={}
 for name,(q,mem) in PROFILES.items():
  candidates=[]
  for mode in MODES:
   a=[x for x in old if x['mode']==mode];assert len(a)==5
   if max(float(x['nll_delta']) for x in a)<=q and min(float(x['saved_reduction_pct']) for x in a)>=mem:
    candidates.append((-st.median(float(x['time_reduction_pct']) for x in a),mode))
  result[name]=min(candidates)[1] if candidates else None
 return result

def select(rows,project):
 base=next(x for x in rows if x['mode']=='000');result={}
 for name,(q,mem) in PROFILES.items():
  a=[x for x in rows if x['val_nll']-base['val_nll']<=q and 100*(1-max(x['saved_bytes'])/max(base['saved_bytes']))>=mem]
  result[name]=min(a,key=lambda x:(x['ns']*(165 if x['mode']=='short' else 180)/x['steps'] if project else x['ns'],x['mode']))['mode'] if a else None
 return result

def loadlib():
 lib=ctypes.CDLL(str(R.parent/'stage25'/'stream.so'));lib.stream_adamw.argtypes=[ctypes.POINTER(s.adam.Item),ctypes.c_int];lib.stream_adamw.restype=None
 return lib

def main():
 seed=int(sys.argv[1]);assert seed in SEEDS
 lib=loadlib();data,manifest,_=s.corpus();m=s.make(seed);assert sum(p.numel() for p in m.parameters())==446112
 pre=s.train(m,s.batches(data['train'],seed+10000,280),'dense',seed,280)
 bs=s.batches(data['train'],seed+20000,180);val=s.batches(data['val'],27400,12);test=s.batches(data['test'],27401,24)
 env=dict(cpu=next(x.split(':',1)[1].strip() for x in open('/proc/cpuinfo') if x.startswith('model name')),python=platform.python_version(),torch=s.torch.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=s.torch.get_num_threads(),clock='uncontrolled',parallel_workers=3,compiler=subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=s.adam.FLAGS,threadpools=s.threadpool_info());assert len(env['affinity'])==env['threads']==1
 a=s.audit(seed,m,bs[0],lib);static=static_policy();pilot=[];full=[]
 start=time.perf_counter_ns();order=list(MODES);random.Random(seed+71).shuffle(order)
 for mode in order:
  z=copy.deepcopy(m);r=s.run(z,bs[:11 if mode=='short' else PILOT],mode,seed,lib);r['val_nll']=s.evaluate(z,val);pilot.append(r)
 adaptive=select(pilot,True);search_ns=time.perf_counter_ns()-start
 # Freeze decisions before any full validation/test scores are computed.
 s.dump(R/f'pilot_{seed}.json',dict(seed=seed,pilot=pilot,adaptive=adaptive,static=static,search_ns=search_ns))
 print(seed,'pilot',adaptive,round(search_ns/1e9,3),flush=True)
 order=list(MODES);random.Random(seed+81).shuffle(order)
 for mode in order:
  z=copy.deepcopy(m);r=s.run(z,bs[:165] if mode=='short' else bs,mode,seed,lib);r.update(val_nll=s.evaluate(z,val),nll=s.evaluate(z,test));full.append(r)
  print(seed,mode,round(r['nll'],6),round(r['ns']/1e9,3),flush=True)
 oracle=select(full,False)
 assert len(pilot)==len(full)==9 and len({x['mode'] for x in full})==9
 s.dump(R/f'seed_{seed}.json',dict(seed=seed,environment=env,manifest=manifest,pretrain=pre,audit=a,pilot=pilot,full=full,static=static,adaptive=adaptive,oracle=oracle,search_ns=search_ns))
if __name__=='__main__':main()
