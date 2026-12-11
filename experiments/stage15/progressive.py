"""Training-time partial reconfiguration experiment. See protocol.md."""
import argparse,csv,json,math,platform,random,time
from pathlib import Path
from types import SimpleNamespace
import scale as s
from mapping import b,c,torch,np,F
R=Path(__file__).resolve().parent
STEPS=144; MARKS=(36,72,108,144); V=2048; T=64; B=2
MODES=['dense','narrow','mapped','oneshot','progressive','adaptive']

def params(m):return sum(p.numel() for p in m.parameters())
def mac(m,D):
 out=V*D+len(m.blocks)*D*(T+1)
 for bl in m.blocks:
  a,f=bl.att,bl.ff;out+=4*D*D if a.mode=='mha' else 2*D*D+3*D*a.r
  out+=2*D*(f.a.out_features if isinstance(f,b.Aff) else f.up.out_features)
 return out

def saved(D,N,i):return 4*D*D-(2*D*D+3*D*(D//4))+(0 if i<N//3 else 2*D*(2*D-D//4))

@torch.no_grad()
def fit(m,inds,cal,D,N):
 m.eval();xs={i:[] for i in inds if i>=N//3};hooks=[]
 for i in xs:
  def hook(mod,args,i=i):xs[i].append(args[0].reshape(-1,D).detach().clone())
  hooks.append(m.blocks[i].ff.register_forward_pre_hook(hook))
 for x,_ in cal:m(x)
 for h in hooks:h.remove()
 result={}
 for i in inds:
  bl=m.blocks[i];assert bl.att.mode=='mha';a=s.e.Att(SimpleNamespace(qkv=bl.att.qkv,proj=bl.att.proj),f'r{D//4}');ff=None
  if i in xs:
   x=torch.cat(xs[i]);y=bl.ff(x);xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym
   w=torch.linalg.solve(xc.T@xc+torch.eye(D)*.01,xc.T@yc).T;u,sv,vh=torch.linalg.svd(w,full_matrices=False)
   ff=b.Aff();r=D//4;ff.a.weight.copy_(vh[:r]);ff.b.weight.copy_(u[:,:r]*sv[:r]);ff.b.bias.copy_(ym-ff.b.weight@(ff.a.weight@xm))
  result[i]=(a,ff)
 return result

def install(m,i,candidate):
 bl=m.blocks[i];old=(bl.att,bl.ff);bl.att=candidate[0]
 if candidate[1] is not None:bl.ff=candidate[1]
 return old

def restore(m,i,old):m.blocks[i].att,m.blocks[i].ff=old

def optimizer(m,lr,previous=None):
 opt=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01);keep=new=0
 for p in m.parameters():
  if previous is not None and p in previous.state:opt.state[p]=previous.state[p];keep+=p.numel();assert opt.state[p] is previous.state[p]
  else:new+=p.numel()
 return opt,keep,new

@torch.no_grad()
def reconfigure(m,opt,mode,step,remaining,cal,va,D,N,lr):
 st=time.perf_counter();ct=vt=extra=0;chosen=[];oldmac=mac(m,D);nv=sum(y.numel() for _,y in va);nc=sum(y.numel() for _,y in cal)
 pre=s.e.evaluate(m,va)[0];vt+=nv;extra+=nv*oldmac;take=len(remaining) if mode=='oneshot' else N//3
 if mode=='adaptive':
  for _ in range(take):
   here=mac(m,D);before=s.e.evaluate(m,va)[0];vt+=nv;extra+=nv*here
   candidates=fit(m,remaining,cal,D,N);ct+=nc;extra+=nc*here
   ref=m(va[0][0]).clone();extra+=va[0][0].numel()*here;scores=[]
   for i,candidate in candidates.items():
    old=install(m,i,candidate)
    try:after=s.e.evaluate(m,va)[0];vt+=nv;extra+=nv*mac(m,D)
    finally:restore(m,i,old)
    scores.append(((after-before)/saved(D,N,i),i,after))
   assert torch.equal(m(va[0][0]),ref),'rollback changed logits';extra+=va[0][0].numel()*here
   _,i,_=min(scores);install(m,i,candidates[i]);remaining.remove(i);chosen.append(i)
 else:
  inds=sorted(remaining,reverse=True)[:take];candidates=fit(m,inds,cal,D,N);ct+=nc;extra+=nc*oldmac
  for i in inds:install(m,i,candidates[i]);remaining.remove(i);chosen.append(i)
 opt,keep,new=optimizer(m,lr,opt);post=s.e.evaluate(m,va)[0];vt+=nv;extra+=nv*mac(m,D)
 return opt,dict(step=step,chosen=';'.join(map(str,chosen)),remaining=len(remaining),pre_val_nll=pre,post_val_nll=post,delta=post-pre,sec=time.perf_counter()-st,cal_tokens=ct,selection_val_tokens=vt,extra_forward_mac=extra,optimizer_state_preserved_params=keep,optimizer_state_new_params=new,mac_before=oldmac,mac_after=mac(m,D))

def run(D,N,seed,data,modes):
 target=params(s.scratch(D,N,'mapped',seed));small=min(range(4,D+1,4),key=lambda w:abs((V+256)*w+2*w+N*(8*w*w+11*w)-target))
 tr=s.batch(data['train'],seed+10,STEPS);va=s.batch(data['val'],seed+20,6);te=s.batch(data['test'],seed+30,24);cal={j:s.batch(data['train'],seed+400+j,4) for j in MARKS[:-1]}
 order=MODES.copy();random.Random(seed+D).shuffle(order)
 for mode in [m for m in order if m in modes]:
  d=small if mode=='narrow' else D;m=s.scratch(d,N,'mapped' if mode=='mapped' else 'dense',seed);s.cfg(d,N);opt,_,_=optimizer(m,.002)
  start=time.perf_counter();train_sec=conv_sec=0.;fmac=extra=0;events=[];curves=[];remaining=list(range(N));initial=params(m)
  for j,(x,y) in enumerate(tr,1):
   lr=.002 if j<=72 else .001
   for g in opt.param_groups:g['lr']=lr
   m.train();fmac+=mac(m,d)*y.numel();st=time.perf_counter();opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x).reshape(-1,V),y.flatten());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();train_sec+=time.perf_counter()-st
   if (mode=='oneshot' and j==72) or (mode in ('progressive','adaptive') and j in MARKS[:-1]):
    opt,e=reconfigure(m,opt,mode,j,remaining,cal[j],va,d,N,lr);events.append(e);conv_sec+=e['sec'];extra+=e['extra_forward_mac']
   if j in MARKS:curves.append(dict(step=j,val_nll=s.e.evaluate(m,va)[0],params=params(m),train_sec=train_sec,reconfig_sec=conv_sec,forward_mac_train=fmac))
  if mode in ('oneshot','progressive','adaptive','mapped'):
   assert all(bl.att.mode==f'r{D//4}' for bl in m.blocks);assert all(isinstance(bl.ff,b.Aff)==(i>=N//3) for i,bl in enumerate(m.blocks));assert params(m)==target
  if mode in ('oneshot','progressive','adaptive'):assert not remaining
  nll,acc,nt=s.e.evaluate(m,te);wall=time.perf_counter()-start;x=te[0][0][:1];m.eval()
  with torch.no_grad():
   ref=m(x)[:,-1:];z=s.e.make_decode(m,x)();err=float((ref-z).abs().max());match=int(torch.equal(ref.argmax(-1),z.argmax(-1)));xp=x.clone();xp[:,32:]=(xp[:,32:]+1)%V;future=float((m(x)[:,:32]-m(xp)[:,:32]).abs().max());assert err<2e-4 and future<2e-5
  key=dict(D=D,N=N,seed=seed,mode=mode);row=dict(**key,width=d,initial_params=initial,final_params=params(m),final_forward_mac_per_token=mac(m,d),train_forward_mac=fmac,reconfig_forward_mac=extra,train_tokens=STEPS*B*T,train_sec=train_sec,reconfig_sec=conv_sec,total_sec=train_sec+conv_sec,wall_sec=wall,test_nll=nll,test_ppl=math.exp(nll),test_acc=acc,test_tokens=nt,reconfig_events=len(events));checks=[dict(**key,decode_error=err,argmax_match=match,causal_error=future,final_shape_ok=True)]
  for name,ls in [('raw',[row]),('curve',[dict(**key,**r) for r in curves]),('events',[dict(**key,**r) for r in events]),('checks',checks)]:
   if ls:
    with (R/f'{name}_{D}_{seed}_{mode}.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(ls[0]));w.writeheader();w.writerows(ls)
  print('RESULT',D,seed,mode,round(nll,5),round(row['total_sec'],3),params(m),flush=True)
  if D==168 and seed==1501 and mode=='adaptive':torch.save(dict(D=d,N=N,mode='mapped',state=m.state_dict()),R/'adaptive_168_1501.pt')

def main():
 p=argparse.ArgumentParser();p.add_argument('D',type=int);p.add_argument('N',type=int);p.add_argument('seed',type=int);p.add_argument('--modes',nargs='+',choices=MODES,default=MODES);a=p.parse_args();s.cfg(a.D,a.N);d=c.read_data();run(a.D,a.N,a.seed,d,a.modes)
if __name__=='__main__':main()
