"""Stage 28: held-out width scaling of the Stage 27 historical policy."""
import pathlib,sys,importlib.util,copy,random,json,os,ctypes,platform,hashlib
R=pathlib.Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('stage26_bench',R.parent/'stage26'/'bench.py')
base=importlib.util.module_from_spec(spec);spec.loader.exec_module(base)
import run as arch
T=base.torch
PRE=140; STEPS=90; SEEDS=range(2801,2805); WIDTHS=(192,288)
MODES=('000','001','100','101','short')
def main():
 d,seed=map(int,sys.argv[1:3]);assert d in WIDTHS and seed in SEEDS
 arch.D=d;arch.H=d//24;arch.G=arch.H//2;arch.DH=24;arch.M=2*d
 base.STEPS=STEPS
 lib=ctypes.CDLL(str(R.parent/'stage25'/'stream.so'));lib.stream_adamw.argtypes=[ctypes.POINTER(base.adam.Item),ctypes.c_int];lib.stream_adamw.restype=None
 data,manifest,_=base.corpus();m=base.make(seed);n=sum(p.numel() for p in m.parameters());assert n==27*d*d+2048*d+7*d
 dense_mac=3*(27*d*d+2048*d);gated_mac=dense_mac-12*d*d;short=round(STEPS*gated_mac/dense_mac)
 pre=base.train(m,base.batches(data['train'],seed+10000,PRE),'dense',seed,PRE)
 bs=base.batches(data['train'],seed+20000,STEPS);test=base.batches(data['test'],28400,24);val=base.batches(data['val'],28401,12)
 a=base.audit(seed,m,bs[0],lib);order=list(MODES);random.Random(seed+41).shuffle(order);rows=[];weights={}
 for mode in order:
  z=copy.deepcopy(m);r=base.run(z,bs[:short] if mode=='short' else bs,mode,seed,lib)
  r.update(nll=base.evaluate(z,test),val=base.evaluate(z,val));rows.append(r)
  weights[mode]=T.cat([p.detach().flatten() for p in z.parameters()]);print(d,seed,mode,r['nll'],r['ns']/1e9,flush=True)
 for r in rows:
  ref='short' if r['mode']=='short' else r['mode'][0]+'00';r['same_gate_weight_max']=float((weights[r['mode']]-weights[ref]).abs().max())
 env=dict(cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),python=platform.python_version(),torch=T.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=T.get_num_threads(),clock='uncontrolled')
 assert len(env['affinity'])==env['threads']==1
 out=dict(width=d,seed=seed,parameters=n,dense_mac_per_token=dense_mac,gated_mac_per_token=gated_mac,short_steps=short,pretrain=pre,manifest=manifest,environment=env,audit=a,training=rows)
 base.dump(R/f'width{d}_seed{seed}.json',out)
if __name__=='__main__':main()
