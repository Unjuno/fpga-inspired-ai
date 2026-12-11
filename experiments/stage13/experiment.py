import common as c
from common import b,torch,np,F,math,time,copy,json,random,sys
from torch import nn
import itertools,pathlib
R=pathlib.Path(__file__).parent
D=48; H=4; d=12; N=3; V=2048; T=256; B=4
b.V=V;b.T=T;b.B=B
BUDGET=31104; KVBUDGET=72; STEPS=40
FFOPS={'F':96,'M':48,'S':24,'L':12,'U42':42,'U36':36}
class Att(nn.Module):
 def __init__(self,old,mode):
  super().__init__();self.mode=mode;self.proj=copy.deepcopy(old.proj)
  if mode=='mha':self.qkv=copy.deepcopy(old.qkv);self.cdim=96
  else:
   self.q=nn.Linear(D,D);self.q.load_state_dict({'weight':old.qkv.weight[:D].detach().clone(),'bias':old.qkv.bias[:D].detach().clone()})
   if mode.startswith('g'):
    self.g=int(mode[1:]);self.cdim=2*self.g*d;self.kv=nn.Linear(D,self.cdim)
    with torch.no_grad():
     self.kv.weight.copy_(old.qkv.weight[D:].reshape(2,self.g,H//self.g,d,D).mean(2).reshape(self.cdim,D));self.kv.bias.copy_(old.qkv.bias[D:].reshape(2,self.g,H//self.g,d).mean(2).reshape(-1))
   else:
    self.r=int(mode[1:]);self.cdim=self.r;self.down=nn.Linear(D,self.r,bias=False);self.up=nn.Linear(self.r,2*D)
    with torch.no_grad():
     u,s,vh=torch.linalg.svd(old.qkv.weight[D:],full_matrices=False);self.down.weight.copy_(vh[:self.r]);self.up.weight.copy_(u[:,:self.r]*s[:self.r]);self.up.bias.copy_(old.qkv.bias[D:])
 def project(self,x):
  if self.mode=='mha':q,c=self.qkv(x).split((D,2*D),dim=-1)
  else:q=self.q(x);c=self.kv(x) if self.mode.startswith('g') else self.down(x)
  return q,c
 def unpack(self,c):
  B,T=c.shape[:2];g=self.g if self.mode.startswith('g') else H
  if self.mode.startswith('r'):c=self.up(c)
  k,v=c.reshape(B,T,2,g,d).permute(2,0,3,1,4).unbind(0)
  if g!=H:k=k.repeat_interleave(H//g,1);v=v.repeat_interleave(H//g,1)
  return k,v
 def forward(self,x):
  B,T=x.shape[:2];q,c=self.project(x);k,v=self.unpack(c);q=q.reshape(B,T,H,d).transpose(1,2);a=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,T,D);return self.proj(a)
class Block(nn.Module):
 def __init__(self,old,att,ff):super().__init__();self.n1=copy.deepcopy(old.n1);self.n2=copy.deepcopy(old.n2);self.att=att;self.ff=ff
 def forward(self,x):x=x+self.att(self.n1(x));return x+self.ff(self.n2(x))
class LM(nn.Module):
 def __init__(self,old,atts,ffs):
  super().__init__();self.emb=copy.deepcopy(old.emb);self.pos=copy.deepcopy(old.pos);self.norm=copy.deepcopy(old.norm);self.blocks=nn.ModuleList([Block(o,copy.deepcopy(a),copy.deepcopy(f)) for o,a,f in zip(old.blocks,atts,ffs)])
 def hidden(self,x):
  h=self.emb(x)+self.pos(torch.arange(x.shape[1]))
  for bl in self.blocks:h=bl(h)
  return self.norm(h)
 def forward(self,x):return F.linear(self.hidden(x),self.emb.weight)
@torch.no_grad()
def evaluate(m,bs):
 m.eval();nll=0.;acc=n=0
 for x,y in bs:
  z=m(x);nll+=float(F.cross_entropy(z.reshape(-1,V),y.flatten(),reduction='sum'));acc+=int((z.argmax(-1)==y).sum());n+=y.numel()
 return nll/n,acc/n,n
@torch.no_grad()
def fflibrary(old,bs):
 xs=[[] for _ in range(N)];hooks=[]
 for i,bl in enumerate(old.blocks):
  def hook(mod,args,i=i):xs[i].append(args[0].reshape(-1,D).detach())
  hooks.append(bl.ff.register_forward_pre_hook(hook))
 for x,_ in bs:old(x)
 for h in hooks:h.remove()
 out=[]
 for i,bl in enumerate(old.blocks):
  x=torch.cat(xs[i]);o=bl.ff;y=o(x);a=o.act(o.up(x));order=(a.square().mean(0).sqrt()*o.down.weight.norm(dim=0)).argsort(descending=True)
  xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym;w=torch.linalg.solve(xc.T@xc+torch.eye(D)*.01,xc.T@yc).T;u,s,vh=torch.linalg.svd(w,full_matrices=False);aff=b.Aff();aff.a.weight.copy_(vh[:12]);aff.b.weight.copy_(u[:,:12]*s[:12]);aff.b.bias.copy_(ym-aff.b.weight@(aff.a.weight@xm));lib={'F':copy.deepcopy(o),'L':aff}
  for key in ('M','S','U42','U36'):
   h=FFOPS[key];ix=order[:h];sm=b.FF(h);sm.up.weight.copy_(o.up.weight[ix]);sm.up.bias.copy_(o.up.bias[ix]);sm.down.weight.copy_(o.down.weight[:,ix]);sm.down.bias.copy_(o.down.bias);sm.down.bias.add_((y-sm(x)).mean(0));lib[key]=sm
  out.append(lib)
 return out

def amac(a):return 4*D*D if a=='mha' else 2*D*D+2*D*d*int(a[1:]) if a.startswith('g') else 2*D*D+3*D*int(a[1:])
def cmac(ats,ffs):return sum(amac(a)+2*D*FFOPS[f] for a,f in zip(ats,ffs))
def cache(ats):return sum(96 if a=='mha' else 2*d*int(a[1:]) if a.startswith('g') else int(a[1:]) for a in ats)
def construct(old,alib,flib,ats,ffs):return LM(old,[alib[i][a] for i,a in enumerate(ats)],[flib[i][f] for i,f in enumerate(ffs)])
def loss(m,x,y,method):
 h=m.hidden(x).reshape(-1,D);return c.VocabCE.apply(h,m.emb.weight,y.flatten(),512) if method=='stream' else F.cross_entropy(h@m.emb.weight.T,y.flatten())
def train(m,bs,method,local=False,time_budget=None):
 m.train()
 if local:
  for p in m.parameters():p.requires_grad_(False)
  for p in m.blocks[0].parameters():p.requires_grad_(True)
 ps=[p for p in m.parameters() if p.requires_grad];opt=torch.optim.AdamW(ps,lr=.001,weight_decay=.01)
 start=time.perf_counter();steps=0
 for x,y in bs:
  opt.zero_grad(set_to_none=True);l=loss(m,x,y,method);l.backward();torch.nn.utils.clip_grad_norm_(ps,1.);opt.step();steps+=1
  if time_budget is not None and time.perf_counter()-start>=time_budget:break
 return time.perf_counter()-start,steps,sum(p.numel() for p in ps)
@torch.no_grad()
def fold(m):
 lib=[]
 for bl in m.blocks:
  a=bl.att
  if a.mode.startswith('r'):
   r=a.r;wk,wv=a.up.weight.reshape(2,H,d,r).unbind(0);bq=a.q.bias.reshape(H,d);wq=a.q.weight.reshape(H,d,D);wout=a.proj.weight.reshape(D,H,d);bv=a.up.bias[D:].reshape(H,d)
   qmat=torch.einsum('hdr,hdi->hri',wk,wq).reshape(H*r,D);qb=torch.einsum('hdr,hd->hr',wk,bq).reshape(H*r)
   omat=torch.einsum('ohd,hdr->ohr',wout,wv).reshape(D,H*r);ob=a.proj.bias+torch.einsum('ohd,hd->o',wout,bv)
   lib.append((qmat.contiguous(),qb.contiguous(),omat.contiguous(),ob.contiguous()))
  else:lib.append(None)
 return lib
@torch.no_grad()
def make_decode(m,x,steps=1):
 B,T=x.shape;pre=T-steps;h=m.emb(x[:,:pre])+m.pos(torch.arange(pre));buf=[];fs=fold(m)
 for bl in m.blocks:
  a=bl.att;q,cc=a.project(bl.n1(h));cv=cc.new_empty((B,T,a.cdim));cv[:,:pre].copy_(cc);buf.append(cv);k,v=a.unpack(cc);q=q.reshape(B,pre,H,d).transpose(1,2);z=F.scaled_dot_product_attention(q,k,v,is_causal=True).transpose(1,2).reshape(B,pre,D);h=h+a.proj(z);h=h+bl.ff(bl.n2(h))
 def run():
  out=[]
  for j in range(pre,T):
   h=m.emb(x[:,j:j+1])+m.pos(torch.tensor([j]))
   for i,(bl,cc) in enumerate(zip(m.blocks,buf)):
    a=bl.att;t=bl.n1(h);f=fs[i]
    if f is None:q,z=a.project(t)
    else:q=F.linear(t,f[0],f[1]);z=a.down(t)
    cc[:,j:j+1].copy_(z);past=cc[:,:j+1]
    if f is None:
     k,v=a.unpack(past);q=q.reshape(B,1,H,d).transpose(1,2);z=F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape(B,1,D);z=a.proj(z)
    else:
     q=q.reshape(B,1,H,a.r).transpose(1,2);z=past.unsqueeze(1).expand(-1,H,-1,-1);z=F.scaled_dot_product_attention(q,z,z,scale=d**-.5).transpose(1,2).reshape(B,1,H*a.r);z=F.linear(z,f[2],f[3])
    h=h+z;h=h+bl.ff(bl.n2(h))
   out.append(F.linear(m.norm(h),m.emb.weight))
  return torch.cat(out,1)
 return run
def main(seed):
 start=time.perf_counter();torch.manual_seed(seed+13000);data=c.read_data();old=b.LM();old.load_state_dict(torch.load(R/f'context256_{seed}.pt',map_location='cpu',weights_only=True));old.eval()
 cal=b.batches(data['train'],seed+13001,6);va=b.batches(data['val'],seed+13002,3);te=b.batches(data['test'],seed+13003,12);tr=b.batches(data['train'],seed+13004,STEPS);search=[]
 t0=time.perf_counter();flib=fflibrary(old,cal);alib=[{a:Att(bl,a) for a in ('mha','g1','g2','r12','r24')} for bl in old.blocks]
 with torch.no_grad():
  for ats in itertools.product(('r12','r24'),repeat=N):
   for ffs in itertools.product(('F','M','S','L'),repeat=N):
    mac=cmac(ats,ffs)
    if mac>BUDGET or cache(ats)>KVBUDGET:continue
    m=construct(old,alib,flib,ats,ffs);v=evaluate(m,va)[0];search.append(dict(seed=seed,ats='/'.join(ats),ffs='/'.join(ffs),block_mac=mac,cache_elements=cache(ats),val_nll=v))
 best=min(search,key=lambda x:(x['val_nll'],x['block_mac'],x['cache_elements']));ats=tuple(best['ats'].split('/'));ffs=tuple(best['ffs'].split('/'));searchsec=time.perf_counter()-t0;c.save(f'search_{seed}.csv',search);print('selected',seed,best,'search seconds',searchsec,'count',len(search),flush=True)
 plans={
  'dense':(('mha',)*N,('F',)*N,'dense',False),'dense_stream':(('mha',)*N,('F',)*N,'stream',False),
  'mqa_uniform':(('g1',)*N,('M',)*N,'stream',False),'gqa_uniform':(('g2',)*N,('U36',)*N,'stream',False),
  'latent_uniform':(('r12',)*N,('U42',)*N,'stream',False),'ff_only':(('mha',)*N,ffs,'stream',False),
  'kv_only':(ats,('F',)*N,'stream',False),'integrated_dense':(ats,ffs,'dense',False),
  'integrated_stream':(ats,ffs,'stream',False),'integrated_local':(ats,ffs,'stream',True)}
 rows=[];models={};checks=[];order=list(plans);random.Random(seed).shuffle(order)
 for name in order:
  aa,ff,method,local=plans[name];m=construct(old,alib,flib,aa,ff);before=evaluate(m,va)[0]
  if name=='dense':
   with torch.no_grad():
    z=m(te[0][0]);ref=old(te[0][0]);e=float((z-ref).abs().max());assert e<1e-4;checks.append(dict(seed=seed,name='baseline_rebuild',max_error=e,mismatch=int((z.argmax(-1)!=ref.argmax(-1)).sum()),tokens=te[0][0].numel()))
  sec,steps,upd=train(m,tr,method,local);v=evaluate(m,va);ev=evaluate(m,te);m.eval();models[name]=m
  rows.append(dict(seed=seed,name=name,ats='/'.join(aa),ffs='/'.join(ff),loss_method=method,local=local,block_mac=cmac(aa,ff),cache_elements=cache(aa),params=sum(p.numel() for p in m.parameters()),updated_params=upd,steps=steps,train_sec=sec,search_sec=searchsec if name.startswith('integrated') else 0.,before_val_nll=before,val_nll=v[0],test_nll=ev[0],test_ppl=math.exp(ev[0]),test_acc=ev[1],test_tokens=ev[2],logit_tile_bytes=B*T*(512 if method=='stream' else V)*4))
  print('result',seed,name,round(ev[0],5),round(sec,3),flush=True)
  if name in ('dense','integrated_stream','mqa_uniform','latent_uniform'):torch.save({'state':m.state_dict(),'ats':aa,'ffs':ff},R/f'{name}_{seed}.pt')
 c.save(f'raw_{seed}.csv',rows)
 for label,aa,ff in [('dense',('mha',)*N,('F',)*N),('integrated',ats,ffs)]:
  mm=construct(old,alib,flib,aa,ff);x,y=tr[0];ls=[];gs=[]
  for method in ('dense','stream'):
   mm.zero_grad(set_to_none=True);l=loss(mm,x,y,method);l.backward();ls.append(float(l.detach()));gs.append({n:p.grad.clone() for n,p in mm.named_parameters()})
  diff=max(float((gs[0][n]-gs[1][n]).abs().max()) for n in gs[0]);assert diff<1e-5 and abs(ls[0]-ls[1])<1e-5;checks.append(dict(seed=seed,name=label+'_gradient',max_error=diff,mismatch=0,tokens=x.numel()))
 timings=[]
 for length in (48,256):
  for batch in (1,4):
   x=te[0][0][:batch,:length]
   with torch.no_grad():
    funcs={k:make_decode(m,x) for k,m in models.items()}
    for k,m in models.items():
     ref=m(x);out=make_decode(m,x,steps=4)();e=float((ref[:,-4:]-out).abs().max());mis=int((ref[:,-4:].argmax(-1)!=out.argmax(-1)).sum());assert e<1e-4,(k,e)
     e2=float((funcs[k]()-ref[:,-1:]).abs().max());assert e2<1e-4
     checks.append(dict(seed=seed,name=k+f'_cache_{batch}_{length}',max_error=max(e,e2),mismatch=mis,tokens=batch*4))
    for k,r in c.timed(funcs,repeats=21,seed=seed+length+batch).items():timings.append(dict(seed=seed,name=k,mode='decode',T=length,B=batch,**r))
    for k,r in c.timed({k:lambda m=m:m(x) for k,m in models.items()},repeats=11,seed=seed+length+batch).items():timings.append(dict(seed=seed,name=k,mode='prefill',T=length,B=batch,**r))
 c.save(f'checks_{seed}.csv',checks);c.save(f'timings_{seed}.csv',timings)
 budgetrows=[];bs=b.batches(data['train'],seed+13004,200);order=['dense_stream','mqa_uniform','gqa_uniform','latent_uniform','integrated_stream'];random.Random(seed+1).shuffle(order)
 for k in order:
  aa,ff,method,local=plans[k];m=construct(old,alib,flib,aa,ff);sec,steps,upd=train(m,bs,method,False,1.2);ev=evaluate(m,te);budgetrows.append(dict(seed=seed,name=k,budget_sec=1.2,actual_sec=sec,steps=steps,test_nll=ev[0],test_ppl=math.exp(ev[0])));print('budget',seed,k,steps,round(sec,3),round(ev[0],5),flush=True)
 c.save(f'time_budget_{seed}.csv',budgetrows)
 env=dict(seed=seed,seconds=time.perf_counter()-start,python=sys.version,torch=torch.__version__,numpy=np.__version__,cpu=next(s.split(':',1)[1].strip() for s in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),threads=torch.get_num_threads(),threadpools=c.threadpool_info(),tokens={k:len(v) for k,v in data.items()},search_candidates=len(search),search_sec=searchsec)
 (R/f'environment_{seed}.json').write_text(json.dumps(env,indent=2));print('DONE',seed,env['seconds'],flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
