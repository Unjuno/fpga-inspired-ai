import experiment as e
from experiment import b,c,torch,F,np,time,math,json,sys,R
import csv,resource,re,ast,pathlib,hashlib,gc

def loaded(name,seed):
 old=b.LM();ck=torch.load(R/f'{name}_{seed}.pt',map_location='cpu',weights_only=True);aa=ck['ats'];ff=ck['ffs'];m=e.LM(old,[e.Att(bl,a) for bl,a in zip(old.blocks,aa)],[b.Aff() if f=='L' else b.FF(e.FFOPS[f]) for f in ff]);m.load_state_dict(ck['state']);return m

def memory(name,seed):
 torch.manual_seed(seed);m=loaded('dense' if name.startswith('dense') else 'integrated_stream',seed);opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=.01);method='dense' if name=='dense' else 'stream';x=torch.randint(e.V,(e.B,e.T));y=torch.randint(e.V,x.shape)
 def step(x,y):
  opt.zero_grad(set_to_none=True);l=e.loss(m,x,y,method);l.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();return float(l.detach())
 step(x[:1,:8],y[:1,:8]);opt.zero_grad(set_to_none=True);gc.collect();base=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 loss=step(x,y);peak=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss;assert math.isfinite(loss)
 print(json.dumps(dict(seed=seed,name=name,base_kib=base,peak_kib=peak,additional_kib=peak-base,loss=loss)))

def transfer():
 data=c.read_data();rows=[];allrows={s:list(csv.DictReader(open(R/f'search_{s}.csv'))) for s in (1101,1102,1103)}
 # Architecture only from the other two seeds. Use their per-candidate mean validation NLL.
 for seed in (1101,1102,1103):
  other=[s for s in allrows if s!=seed];scores={}
  for s in other:
   for r in allrows[s]:scores.setdefault((r['ats'],r['ffs']),[]).append(float(r['val_nll']))
  choice=min(scores,key=lambda k:np.mean(scores[k]));aa=tuple(choice[0].split('/'));ff=tuple(choice[1].split('/'));old=b.LM();old.load_state_dict(torch.load(R/f'context256_{seed}.pt',weights_only=True));old.eval();cal=b.batches(data['train'],seed+13001,6);te=b.batches(data['test'],seed+13003,12);tr=b.batches(data['train'],seed+13004,40)
  t0=time.perf_counter();flib=e.fflibrary(old,cal);alib=[{a:e.Att(bl,a)} for a,bl in zip(aa,old.blocks)];m=e.construct(old,alib,flib,aa,ff);convert=time.perf_counter()-t0
  sec,steps,upd=e.train(m,tr,'stream');ev=e.evaluate(m,te);ref=loaded('integrated_stream',seed);pmax=max(float((p-ref.state_dict()[k]).abs().max()) for k,p in m.state_dict().items());rows.append(dict(seed=seed,ats=choice[0],ffs=choice[1],conversion_sec=convert,train_sec=sec,test_nll=ev[0],test_ppl=math.exp(ev[0]),max_param_difference=pmax));print('transfer',rows[-1],flush=True)
 c.save('transfer.csv',rows)

def domain():
 import scipy
 root=pathlib.Path(scipy.__file__).parent;docs=[];files=[]
 # New domain; deterministic order and cap; no use for model or threshold selection.
 for p in sorted(root.rglob('*.py')):
  if any(x in ('test','tests','__pycache__') for x in p.relative_to(root).parts):continue
  try:t=ast.parse(p.read_text(encoding='utf8'))
  except (SyntaxError,UnicodeError,OSError):continue
  parts=[ast.get_docstring(n,clean=True) for n in ast.walk(t) if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef))];s='\n\n'.join(v for v in parts if v and len(v)>=60)
  if s:docs.append(s);files.append(str(p.relative_to(root)))
  if sum(map(len,docs))>=500000:break
 text='\n\n'.join(docs).encode('ascii','replace').decode('ascii');vocab=json.loads((R/'vocab.json').read_text());pieces=re.findall(r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]',text);data=torch.tensor([a for s in pieces for a in ([vocab[s]] if s in vocab else [ord(c) for c in s])],dtype=torch.long);rows=[]
 (R/'domain_manifest.json').write_text(json.dumps(dict(scipy=scipy.__version__,files=files,chars=len(text),sha256=hashlib.sha256(text.encode()).hexdigest(),tokens=len(data)),indent=2))
 for seed in (1101,1102,1103):
  bs=b.batches(data,seed+14000,12)
  for name in ('dense','integrated_stream','mqa_uniform','latent_uniform'):
   ev=e.evaluate(loaded(name,seed),bs);rows.append(dict(seed=seed,name=name,nll=ev[0],ppl=math.exp(ev[0]),acc=ev[1],tokens=ev[2]));print('domain',rows[-1],flush=True)
 c.save('domain.csv',rows)

if __name__=='__main__':
 if sys.argv[1]=='memory':memory(sys.argv[2],int(sys.argv[3]))
 elif sys.argv[1]=='transfer':transfer()
 elif sys.argv[1]=='domain':domain()
