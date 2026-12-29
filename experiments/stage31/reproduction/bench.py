"""Stage29: fixed pretrained checkpoint transfer to third-party package descriptions."""
import sys,pathlib,importlib.util,importlib.metadata as md,copy,random,json,time,hashlib,re,platform,os,statistics as st
R=pathlib.Path(__file__).resolve().parent
W=R/'work'
spec=importlib.util.spec_from_file_location('stage26_bench',W/'stage26'/'bench.py');b=importlib.util.module_from_spec(spec);spec.loader.exec_module(b)
T=b.torch
SEEDS=range(2901,2906);STEPS=180;MODES=('000','001','100','101','short','scratch')
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
def corpus():
 vocab=json.loads((W/'stage18'/'vocab.json').read_text());groups={}
 for d in md.distributions():
  n=re.sub(r'[-_.]+','-',d.metadata.get('Name','').lower());s=d.metadata.get_payload()
  if n and isinstance(s,str) and len(s)>=1000:
   s=s.encode('ascii','replace').decode();v=d.version
   groups.setdefault(n,[]).append((v,s))
 seen=set();data={k:[] for k in ('train','val','test')};docs={k:[] for k in data};dup=0
 for n,ls in sorted(groups.items()):
  h=int(sha(n)[:8],16)%10;k='train' if h<8 else ('val' if h==8 else 'test')
  for v,s in sorted(set(ls)):
   chunks=[]
   for p in re.split(r'\n\s*\n',s):
    p=p.strip();h=sha(' '.join(p.split()))
    if not p:continue
    if h in seen:dup+=1;continue
    seen.add(h);chunks.append(p)
   if not chunks:continue
   txt='\n\n'.join(chunks);data[k].append(txt);docs[k].append(dict(name=n,version=v,sha256=sha(txt)))
 tokens={};info={'dedup_paragraphs':dup,'splits':{}}
 for k,ds in data.items():
  s='\n\n'.join(ds);ids=[a for x in re.findall(r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]',s) for a in ([vocab[x]] if x in vocab else [ord(c) for c in x])];tokens[k]=T.tensor(ids,dtype=T.long);assert len(ids)>10000 and min(ids)>=0 and max(ids)<2048
  info['splits'][k]=dict(tokens=len(ids),sha256=sha(s),documents=docs[k])
 return tokens,info

def pack_checkpoint(seed):
 # Load the original, unfolded Stage18 LM, then concatenate the projections without norm folding.
 from run import LM,lin
 T.manual_seed(seed);m=LM();m.load_state_dict(T.load(W/'stage18'/'dense_1801.pt',map_location='cpu',weights_only=True),strict=True);z=copy.deepcopy(m)
 for x in z.blocks:
  a=x.att;a.pack=lin(T.cat([a.q.weight,a.k.weight,a.v.weight]));a.q=a.k=a.v=None;a.route='native'
  f=x.ff;f.pack=lin(T.cat([f.gate.weight,f.up.weight]));f.gate=f.up=None
 return m,z

def main():
 seeds=SEEDS if len(sys.argv)==1 else (int(sys.argv[1]),);assert all(seed in SEEDS for seed in seeds)
 suffix="" if len(sys.argv)==1 else f"_{seeds[0]}"
 assert len(os.sched_getaffinity(0))==T.get_num_threads()==1
 b.STEPS=STEPS;lib=b.adam.build();data,manifest=corpus();b.dump(R/'manifest.json',manifest)
 test=b.batches(data['test'],29400,48);val=b.batches(data['val'],29401,24);rows=[];audits=[]
 for seed in seeds:
  old,m=pack_checkpoint(seed);x,y=test[0]
  with T.no_grad():err=float((old(x)-m(x)).abs().max())
  assert err<1e-4;init_nll=b.evaluate(m,test);scratch=b.make(seed);scratch_nll=b.evaluate(scratch,test);bs=b.batches(data['train'],seed+20000,STEPS)
  audit=b.audit(seed,m,bs[0],lib);audits.append(dict(pack_max_abs=err,checkpoint_initial_nll=init_nll,scratch_initial_nll=scratch_nll,**audit));b.dump(R/f'audit{suffix}.json',audits)
  models={k:copy.deepcopy(scratch if k=='scratch' else m) for k in MODES};ops={};gg={};results={};rng=random.Random(seed+41)
  for k,z in models.items():
   z.train();gate=int(k[0]) if k not in ('short','scratch') else 0;ops[k]=b.adam.opt(z.parameters(),'stream_batch' if k.endswith('1') else 'fused',lib);gg[k]=b.groups(z);mem=[]
   for i,(x,y) in enumerate(bs[:3]):
    b.set_gate(gg[k],gate,i,seed);ops[k].zero_grad();l,n=b.saved(lambda:b.loss(z,x,y),z.parameters());mem.append(n);l.backward()
   ops[k].zero_grad();results[k]=dict(seed=seed,mode=k,saved_bytes=mem,ns=[],optimizer_ns=[],curve=[])
  for i,(x,y) in enumerate(bs):
   order=[k for k in MODES if k!='short' or i<165];rng.shuffle(order)
   for k in order:
    z=models[k];o=ops[k];gate=int(k[0]) if k not in ('short','scratch') else 0
    t=time.perf_counter_ns();b.set_gate(gg[k],gate,i,seed);o.set_lr(.002*(1-.5*i/STEPS));o.zero_grad();l=b.loss(z,x,y);l.backward();T.nn.utils.clip_grad_norm_(z.parameters(),1.,foreach=True);a=time.perf_counter_ns();o.step();end=time.perf_counter_ns();r=results[k];r['ns'].append(end-t);r['optimizer_ns'].append(end-a)
    if (i+1)%15==0:r['curve'].append(float(l.detach()))
  for k,z in models.items():
   r=results[k];n=len(r['ns']);gate=int(k[0]) if k not in ('short','scratch') else 0;expected=[sum(not gate or j==(i+seed)%3 for i in range(n)) for j in range(3)]
   assert all(int(ops[k].state[p]['step'])==e for g,e in zip(gg[k],expected) for p in g);gp={id(p) for g in gg[k] for p in g};assert all(int(ops[k].state[p]['step'])==n for p in z.parameters() if id(p) not in gp)
   for p in z.parameters():p.requires_grad_(True)
   r.update(nll=b.evaluate(z,test),val=b.evaluate(z,val),ff_updates=expected,steps=n,parameters=sum(p.numel() for p in z.parameters()));rows.append(r);print(seed,k,round(r['nll'],6),round(sum(r['ns'])/1e9,3),flush=True)
  b.dump(R/f'results{suffix}.json',rows)
 b.dump(R/f'environment{suffix}.json',dict(cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),python=platform.python_version(),torch=T.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=T.get_num_threads(),clock='uncontrolled',compiler=b.adam.subprocess.check_output(['g++','--version'],text=True).splitlines()[0],flags=b.adam.FLAGS))
 assert len(rows)==6*len(seeds)
if __name__=='__main__':main()
