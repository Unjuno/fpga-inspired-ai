"""Stage 30: memory-constrained periodic mask scheduling, fixed transfer checkpoint."""
import copy, itertools, json, math, os, pathlib, platform, random, sys, time
import stage29_base as prev
b=prev.b; T=b.torch; R=pathlib.Path(__file__).resolve().parent
SEEDS=range(3001,3006); STEPS=180; SHORT=165
MODES=('dense','short','short_mem','rotate','rotate_mem','pair_mem','selected')

def set_mask(gg,mask):
 for j,g in enumerate(gg):
  for p in g:p.requires_grad_(bool(mask & (1<<j)))

def model(m,route):
 z=copy.deepcopy(m)
 if route=='selective':
  for block in z.blocks:block.ff=b.FF(block.ff)
 z.train();return z

def storage(z,mask,xy):
 set_mask(b.groups(z),mask);x,y=xy
 l,n=b.saved(lambda:b.loss(z,x,y),z.parameters());del l
 return n

def select(m,bs):
 t=time.perf_counter_ns();samples={}
 for route in ('eager','selective'):
  z=model(m,route);samples[route]={str(mask):[storage(z,mask,xy) for xy in bs[:3]] for mask in range(8)};del z
 ref=max(samples['eager']['7']);cap=(9*ref)//10;choices=[]
 for route,vals in samples.items():
  for assignment in itertools.product(range(3),repeat=3):
   motif=tuple(sum(1<<j for j in range(3) if assignment[j]==i) for i in range(3))
   peak=max(max(vals[str(mask)]) for mask in motif)
   if peak>cap:continue
   pairs=sum(math.comb(mask.bit_count(),2) for mask in motif)
   choices.append(dict(route=route,motif=motif,peak=peak,pairs=pairs))
 if not choices:raise RuntimeError('no feasible motif')
 pick=min(choices,key=lambda c:(-c['pairs'],c['peak'],c['route']!='eager',c['motif']))
 return dict(samples=samples,ref=ref,cap=cap,choices=choices,pick=pick,search_ns=time.perf_counter_ns()-t)

def audit(m,xy):
 x,y=xy;out=[]
 for mask in range(8):
  a=model(m,'eager');z=model(m,'selective');set_mask(b.groups(a),mask);set_mask(b.groups(z),mask)
  l=b.loss(a,x,y);q=b.loss(z,x,y);l.backward();q.backward();err=rel=0.;missing=0
  for (n,p),(n2,v) in zip(a.named_parameters(),z.named_parameters()):
   assert n==n2 and (p.grad is None)==(v.grad is None)
   if p.grad is None:missing+=1;continue
   assert T.isfinite(p.grad).all() and T.isfinite(v.grad).all()
   d=p.grad.double()-v.grad.double();err=max(err,float(d.abs().max()));rel=max(rel,float(d.norm()/p.grad.double().norm().clamp_min(1e-12)))
  e=abs(float((l-q).detach()));assert missing==2*(3-mask.bit_count()) and rel<1e-5 and e<1e-5
  out.append(dict(mask=mask,missing=missing,loss_abs=e,grad_abs=err,grad_rel=rel))
 return out

def main(seed):
 assert seed in SEEDS and len(os.sched_getaffinity(0))==T.get_num_threads()==1
 data,manifest=prev.corpus();old,m=prev.pack_checkpoint(seed);bs=b.batches(data['train'],seed+20000,STEPS);test=b.batches(data['test'],30400,48);val=b.batches(data['val'],30401,24)
 with T.no_grad():pack_err=float((old(test[0][0])-m(test[0][0])).abs().max())
 assert pack_err<1e-4 and sum(p.numel() for p in m.parameters())==446112
 selection=select(m,bs);b.dump(R/f'selection_{seed}.json',selection)
 routes={'dense':'eager','short':'eager','short_mem':'selective','rotate':'eager','rotate_mem':'selective','pair_mem':'selective','selected':selection['pick']['route']}
 motifs={'dense':(7,),'short':(7,),'short_mem':(7,),'rotate':(1,2,4),'rotate_mem':(1,2,4),'pair_mem':(3,4,0),'selected':tuple(selection['pick']['motif'])}
 models={k:model(m,routes[k]) for k in MODES};ops={k:b.adam.opt(z.parameters(),'fused',None) for k,z in models.items()};gg={k:b.groups(z) for k,z in models.items()};rows={};rng=random.Random(seed+41)
 for k,z in models.items():
  rows[k]=dict(mode=k,route=routes[k],motif=motifs[k],ns=[],optimizer_ns=[],trace=[],curve=[],initial_saved={str(mask):max(selection['samples'][routes[k]][str(mask)]) for mask in set(motifs[k])})
  for i,(x,y) in enumerate(bs[:3]):
   set_mask(gg[k],motifs[k][(i+seed)%len(motifs[k])]);ops[k].zero_grad();b.loss(z,x,y).backward()
  ops[k].zero_grad()
 for i,(x,y) in enumerate(bs):
  order=[k for k in MODES if not k.startswith('short') or i<SHORT];rng.shuffle(order)
  for k in order:
   z=models[k];o=ops[k];mask=motifs[k][(i+seed)%len(motifs[k])];r=rows[k]
   t=time.perf_counter_ns();set_mask(gg[k],mask);o.set_lr(.002*(1-.5*i/STEPS));o.zero_grad();l=b.loss(z,x,y);l.backward();T.nn.utils.clip_grad_norm_(z.parameters(),1.,foreach=True);a=time.perf_counter_ns();o.step();end=time.perf_counter_ns()
   r['ns'].append(end-t);r['optimizer_ns'].append(end-a);r['trace'].append(mask)
   if (i+1)%15==0:r['curve'].append(float(l.detach()))
 for k,z in models.items():
  r=rows[k];n=len(r['ns']);expected=[sum(bool(mask&(1<<j)) for mask in r['trace']) for j in range(3)]
  assert all(int(ops[k].state[p]['step'])==e for g,e in zip(gg[k],expected) for p in g)
  gp={id(p) for g in gg[k] for p in g};assert all(int(ops[k].state[p]['step'])==n for p in z.parameters() if id(p) not in gp)
  post={str(mask):[storage(z,mask,xy) for xy in bs[-3:]] for mask in set(motifs[k])}
  for p in z.parameters():p.requires_grad_(True)
  r.update(nll=b.evaluate(z,test),val=b.evaluate(z,val),ff_updates=expected,steps=n,post_saved=post)
  assert math.isfinite(r['nll']) and math.isfinite(r['val']);print(seed,k,round(r['nll'],6),round(sum(r['ns'])/1e9,3),expected,flush=True)
  if k in ('rotate','rotate_mem','pair_mem','selected'):assert expected==[60]*3
 env=dict(cpu=next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),python=platform.python_version(),torch=T.__version__,affinity=sorted(os.sched_getaffinity(0)),threads=T.get_num_threads(),clock='uncontrolled')
 b.dump(R/f'seed_{seed}.json',dict(seed=seed,pack_error=pack_err,manifest=manifest,environment=env,audit=audit(m,bs[0]),selection=selection,training=list(rows.values())))
if __name__=='__main__':main(int(sys.argv[1]))
