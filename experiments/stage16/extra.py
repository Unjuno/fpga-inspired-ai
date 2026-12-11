"""Additional exact rewrites: complex rotary multiply, GQA native/grouped decode, combined."""
from experiment import *

class AltAttention(Attention):
 def project(self,x,offset):
  if not self.complex_rope:return super().project(x,offset)
  b,t,_=x.shape
  if self.pack is None:q,k,v=self.q(x),self.k(x),self.v(x)
  else:q,k,v=self.pack(x).split([self.h*self.qd,self.g*self.qd,self.g*self.vd],-1)
  q=q.reshape(b,t,self.h,self.qd).transpose(1,2);k=k.reshape(b,t,self.g,self.qd).transpose(1,2);v=v.reshape(b,t,self.g,self.vd).transpose(1,2)
  cis=self.cis[offset:offset+t][None,None]
  def rot(z):
   return torch.view_as_real(torch.view_as_complex(z.unflatten(-1,(-1,2)))*cis).flatten(-2)
  return rot(q),rot(k),v
 def forward(self,x,cache=None,offset=0,return_cache=False):
  b,t,_=x.shape;q,k,v=self.project(x,offset)
  if cache is not None:
   kc,vc=cache;kc[:,:,offset:offset+t].copy_(k);vc[:,:,offset:offset+t].copy_(v);k=kc[:,:,:offset+t];v=vc[:,:,:offset+t]
  mask=(torch.arange(offset+t)[None,:]<=torch.arange(offset,offset+t)[:,None]) if t>1 and offset>0 else None
  if self.route=='group' and t==1:
   # Grouped query heads access the same K/V without physically replicating them.
   qg=q.reshape(b,self.g,self.h//self.g,self.qd)
   a=((qg@k.transpose(-1,-2))*self.scale).softmax(-1)@v
   a=a.reshape(b,self.h,1,self.vd)
  elif self.route=='native':
   a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=t>1 and offset==0,scale=self.scale,enable_gqa=self.g!=self.h)
  else:
   if self.g!=self.h:k=k.repeat_interleave(self.h//self.g,dim=1);v=v.repeat_interleave(self.h//self.g,dim=1)
   a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=t>1 and offset==0,scale=self.scale)
  return self.o(a.transpose(1,2).reshape(b,t,self.h*self.vd))
@torch.no_grad()
def transform(m,packed,complex_rope,route):
 z=copy.deepcopy(m)
 for b in z.blocks:
  if packed:
   g=b.n1.g.detach();b.att.q.weight.mul_(g);b.att.k.weight.mul_(g);b.att.v.weight.mul_(g);b.n1.fold=True;b.att.pack_qkv()
   g=b.n2.g.detach();f=b.ff
   if isinstance(f,Hybrid):f.a.weight.mul_(g);f=f.ff
   f.gate.weight.mul_(g);f.up.weight.mul_(g);b.n2.fold=True;f.pack_gu()
  b.att.__class__=AltAttention;b.att.complex_rope=complex_rope;b.att.route=route
  b.att.register_buffer('cis',torch.complex(b.att.co,b.att.si),persistent=False)
 return z
@torch.no_grad()
def audit(ref,models,bs):
 out=[]
 for name,m in models.items():
  er=ce=ca=0.;mis=0;n=0
  for x,_ in bs[:4]:
   a=ref(x);v=m(x);er=max(er,float((v-a).abs().max()));mis+=int((v.argmax(-1)!=a.argmax(-1)).sum());n+=x.numel()
   cc=m.caches(len(x),x.shape[1]);m(x[:,:-1],cc,0);c=m(x[:,-1:],cc,x.shape[1]-1);ce=max(ce,float((c-v[:,-1:]).abs().max()))
   xx=x.clone();xx[:,32:]=torch.randint(V,xx[:,32:].shape);ca=max(ca,float((m(xx)[:,:32]-v[:,:32]).abs().max()))
  assert max(er,ce,ca)<1e-4 and mis==0,(name,er,ce,ca,mis)
  out.append(dict(mode=name,max_logit_error=er,cache_error=ce,causal_error=ca,mismatch=mis,tokens=n))
 return out
@torch.no_grad()
def bench(models,seed,bs):
 rows=[];rng=random.Random(seed+6);gen=torch.Generator().manual_seed(seed+916)
 for B,T in [(1,64),(1,256),(1,1024),(4,256),(4,1024)]:
  x=torch.randint(V,(B,T+1),generator=gen);cs={k:m.caches(B,T+1) for k,m in models.items()}
  for k,m in models.items():m.eval();m(x[:,:T],cs[k],0,last=True)
  fs={k:lambda m=m,c=cs[k]:m(x[:,T:],c,T,last=True) for k,m in models.items()}
  for k,f in fs.items():
   for _ in range(4):f()
  vals={k:[] for k in fs}
  for rep in range(25):
   keys=list(fs);rng.shuffle(keys)
   for k in keys:
    st=time.perf_counter_ns();fs[k]();vals[k].append((time.perf_counter_ns()-st)/1e6)
  for k,v in vals.items():rows.append(dict(seed=seed,mode=k,kind='decode',B=B,T=T,ms=np.median(v),p10=np.quantile(v,.1),p90=np.quantile(v,.9),repeats=len(v)))
  # Prefill at B=1 only, no fake long-context quality claims.
  if B==1 and T in (64,256,1024):
   fs={k:lambda m=m:m(x[:,:T]) for k,m in models.items()};vals={k:[] for k in fs}
   for f in fs.values():f();f()
   for rep in range(7):
    keys=list(fs);rng.shuffle(keys)
    for k in keys:
     st=time.perf_counter_ns();fs[k]();vals[k].append((time.perf_counter_ns()-st)/1e6)
   for k,v in vals.items():rows.append(dict(seed=seed,mode=k,kind='prefill',B=B,T=T,ms=np.median(v),p10=np.quantile(v,.1),p90=np.quantile(v,.9),repeats=len(v)))
 return rows

def run_extra(seed):
 data=corpus();torch.manual_seed(seed);m=LM();tr=batches(data['train'],seed+10000,STEPS)
 if seed==1601:m.load_state_dict(torch.load(R/'dense_1601.pt',weights_only=True))
 else:train(m,tr)
 m.eval();test=batches(data['test'],seed+40000,4);calbs=batches(data['train'],seed+20000,4);cal=calibrate(m,calbs)
 # Replay the selected model from the archived validation decisions. For this additional inference
 # experiment use pre-fine-tuning parameters; all exact variants share the same weights.
 import csv
 rs=list(csv.DictReader(open(R/f'raw_{seed}.csv')));sel=next(r for r in rs if r['mode']=='joint_selected' and r['phase']=='zero');j=convert(m,cal,sel['chosen_ff']);kv=convert(m,cal,sel['chosen_kv'])
 for i,b in enumerate(j.blocks):b.att=copy.deepcopy(kv.blocks[i].att)
 models={'dense':m,'packed':transform(m,True,False,'repeat'),'complex':transform(m,False,True,'repeat'),'native':transform(m,False,False,'native'),'group':transform(m,False,False,'group'),'packed_complex':transform(m,True,True,'repeat'),'packed_group':transform(m,True,True,'group'),'packed_native':transform(m,True,True,'native'),'joint':j,'joint_packed_group':transform(j,True,True,'group'),'joint_packed_native':transform(j,True,True,'native')}
 checks=audit(m,{k:v for k,v in models.items() if not k.startswith('joint')},test)+audit(j,{k:v for k,v in models.items() if k.startswith('joint')},test)
 for c in checks:c['seed']=seed
 save(f'extra_checks_{seed}.csv',checks);save(f'extra_timings_{seed}.csv',bench(models,seed,test));print('extra done',seed,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);run_extra(p.parse_args().seed)
