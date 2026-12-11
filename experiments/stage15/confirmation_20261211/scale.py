import mapping as e
from mapping import b,c,torch,np,F,math,time,copy,json,random,sys,nn
from pathlib import Path
R=Path(__file__).parent
V=2048;T=64;B=2;MAXT=256

def cfg(D,N):
 e.D=D;e.d=D//4;e.N=N;e.V=V;e.T=MAXT;e.B=B;b.D=D;b.H=2*D;b.N=N;b.V=V;b.T=MAXT;b.B=B
 e.FFOPS={'F':2*D,'M':D,'S':D//2,'L':D//4,'U42':5*D//6,'U36':5*D//6}

def plan(D,N,mode):
 if mode=='dense':return ('mha',)*N,('F',)*N
 ats=(f'r{D//4}',)*N
 if mode=='mapped':ffs=('F',)*(N//3)+('L',)*(N*2//3)
 elif mode=='reverse':ffs=('L',)*(N*2//3)+('F',)*(N//3)
 elif mode=='uniform':ffs=('U42',)*N
 else:raise ValueError(mode)
 return ats,ffs

def scratch(D,N,mode,seed):
 cfg(D,N);torch.manual_seed(seed);old=b.LM();ats,ffs=plan(D,N,mode)
 fs=[b.Aff() if f=='L' else b.FF(e.FFOPS[f]) for f in ffs]
 m=e.LM(old,[e.Att(bl,a) for bl,a in zip(old.blocks,ats)],fs)
 # independent scratch initialization, consistent variance for first factors
 torch.manual_seed(seed+12345)
 for mod in m.modules():
  if isinstance(mod,(nn.Linear,nn.Embedding)):
   nn.init.normal_(mod.weight,std=.02)
   if getattr(mod,'bias',None) is not None:nn.init.zeros_(mod.bias)
 for bl in m.blocks:
  if bl.att.mode.startswith('r'):nn.init.orthogonal_(bl.att.down.weight)
  if isinstance(bl.ff,b.Aff):nn.init.orthogonal_(bl.ff.a.weight)
 return m

def batch(data,seed,n,bs=B,t=T):
 g=torch.Generator().manual_seed(seed);s=torch.randint(0,len(data)-t,(n,bs),generator=g);a=data[s[:,:,None]+torch.arange(t+1)];return [(x[:,:-1],x[:,1:]) for x in a]

def train(m,bs,va,lr,marks):
 opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01);elapsed=0.;curve=[]
 for j,(x,y) in enumerate(bs,1):
  m.train();st=time.perf_counter();opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x).reshape(-1,V),y.reshape(-1));loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();elapsed+=time.perf_counter()-st
  if j in marks:
   ev=e.evaluate(m,va);curve.append(dict(step=j,train_sec=elapsed,val_nll=ev[0],val_ppl=math.exp(ev[0])))
 return elapsed,curve

def run(D,N,seed,pre,ft,pilot=False):
 cfg(D,N);start=time.perf_counter();data=c.read_data();tr=batch(data['train'],seed+10,pre+ft);va=batch(data['val'],seed+20,6);te=batch(data['test'],seed+30,20);cal=batch(data['train'],seed+40,6);x256=batch(data['test'],seed+50,1,1,256)[0][0];rows=[];curves=[];tim=[];checks=[];models={};marks=sorted(set([max(1,pre//2),pre]));ftmarks=sorted(set([max(1,ft//2),ft]));m=scratch(D,N,'dense',seed);target=sum(p.numel() for p in scratch(D,N,'mapped',seed).parameters());small=min(range(4,D+1,4),key=lambda w:abs((V+MAXT)*w+2*w+N*(8*w*w+11*w)-target))
 def record(name,m,d,mode,a,bb,conv,ev0,origin):
  cfg(d,N);ats,ffs=plan(d,N,mode);ev=e.evaluate(m,te);mac=e.cmac(ats,ffs);r=dict(D=D,N=N,seed=seed,pilot=pilot,name=name,actual_D=d,params=sum(p.numel() for p in m.parameters()),block_mac=mac,forward_mac=mac+V*d+N*d*(T+1),cache256_bytes=e.cache(ats)*256*4,pre_sec=a,ft_sec=bb,conversion_sec=conv,total_sec=a+bb+conv,pre_steps=pre,ft_steps=ft,train_tokens=(pre+ft)*B*T,pre_val_nll=ev0,test_nll=ev[0],test_ppl=math.exp(ev[0]),test_acc=ev[1],test_tokens=ev[2],origin=origin);rows.append(r);models[name]=(m,d,mode);print('RESULT',D,seed,name,round(r['test_ppl'],3),round(r['total_sec'],3),flush=True)
 def trace(name,cv,off,sec):
  for r in cv:curves.append(dict(D=D,N=N,seed=seed,name=name,step=r['step']+off,train_sec=r['train_sec']+sec,val_nll=r['val_nll'],val_ppl=r['val_ppl']))
 a,cv=train(m,tr[:pre],va,.002,marks);trace('dense',cv,0,0);ev0=cv[-1]['val_nll'];# teacher model in base layout for conversion
 old=b.LM();old.emb.load_state_dict(m.emb.state_dict());old.pos.load_state_dict(m.pos.state_dict());old.norm.load_state_dict(m.norm.state_dict())
 for p,q in zip(old.blocks,m.blocks):p.n1.load_state_dict(q.n1.state_dict());p.n2.load_state_dict(q.n2.state_dict());p.qkv.load_state_dict(q.att.qkv.state_dict());p.proj.load_state_dict(q.att.proj.state_dict());p.ff.load_state_dict(q.ff.state_dict())
 bb,cv=train(m,tr[pre:],va,.001,ftmarks);trace('dense',cv,pre,a);record('dense',m,D,'dense',a,bb,0.,ev0,'scratch');base_sec=a
 order=['mapped','uniform','reverse','narrow_dense'];random.Random(seed).shuffle(order)
 if pilot:order.remove('reverse')
 for name in order:
  d=small if name=='narrow_dense' else D;mode='dense' if name=='narrow_dense' else name;m=scratch(d,N,mode,seed);a,cv=train(m,tr[:pre],va,.002,marks);trace(name,cv,0,0);ev0=cv[-1]['val_nll'];bb,cv=train(m,tr[pre:],va,.001,ftmarks);trace(name,cv,pre,a);record(name,m,d,mode,a,bb,0.,ev0,'scratch')
 cfg(D,N)
 for mode in (['mapped','uniform'] if pilot else ['mapped','uniform','reverse']):
  ts=time.perf_counter();ats,ffs=plan(D,N,mode);flib=e.fflibrary(old,cal);alib=[{a:e.Att(bl,a)} for bl,a in zip(old.blocks,ats)];m=e.construct(old,alib,flib,ats,ffs);conv=time.perf_counter()-ts;ev0=e.evaluate(m,va)[0];bb,cv=train(m,tr[pre:],va,.001,ftmarks);name='convert_'+mode;trace(name,cv,pre,base_sec+conv);record(name,m,D,mode,base_sec,bb,conv,ev0,'converted')
 # benchmark all with same code, static cache, prefill/fold excluded from decode
 with torch.no_grad():
  for name,(m,d,mode) in models.items():
   cfg(d,N);m.eval();fn=e.make_decode(m,x256);ref=m(x256)[:,-1:];z=fn();err=(z-ref).abs().max().item();assert err<2e-4,(name,err);checks.append(dict(D=D,N=N,seed=seed,name=name,max_logit_error=err,argmax_match=int(torch.equal(z.argmax(-1),ref.argmax(-1)))))
   for t in (64,256):
    x=x256[:,:t];funcs={'prefill':lambda:m(x),'decode':e.make_decode(m,x)}
    for mode0,rec in c.timed(funcs,repeats=11,warm=2,seed=seed+t).items():tim.append(dict(D=D,N=N,seed=seed,name=name,T=t,B=1,mode=mode0,**rec))
 for name,rr in [('raw',rows),('curve',curves),('timings',tim),('checks',checks)]:c.save(f'{name}_{D}_{seed}.csv',rr)
 if D==168 and seed==1401:
  for name,(m,d,mode) in models.items():
   if name in ('dense','mapped','convert_mapped'):torch.save(dict(D=d,N=N,mode=mode,state=m.state_dict()),R/f'{name}_{D}_{seed}.pt')
 print('DONE',D,seed,round(time.perf_counter()-start,3),'narrow',small,flush=True)
if __name__=='__main__':run(*map(int,sys.argv[1:6]),pilot='--pilot' in sys.argv)
