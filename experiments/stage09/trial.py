import run as r
import base as b
import copy, csv, json, math, time, pathlib, random
import numpy as np, torch
R=r.R; TRIAL=8; PERIOD=40
# exploratory follow-up: actual 8-step candidate adaptation, select by validation NLL (never test).
def updates(m,opt,bs):
 for xy in bs:
  r.clear(m);r.loss(m,xy).backward();ps=r.active(m);assert all(p.grad is not None for p in ps);assert all(p.grad is None for p in m.parameters() if not p.requires_grad);torch.nn.utils.clip_grad_norm_(ps,1.);opt.step()
def trial_train(base,mode,bs,probe):
 m=copy.deepcopy(base);hist=[];traces=[];counts=0;maxop=0;ev=0;t0=time.perf_counter();opt=None;selected=None
 for start in range(0,len(bs),PERIOD):
  end=min(start+PERIOD,len(bs));search=start==0 or mode=='trial_dynamic'
  if search:
   candidates=[]
   for i in range(b.N):
    mm=copy.deepcopy(m);r.clear(mm);r.set_active(mm,[i]);oo=r.make_opt(mm)
    if selected==i and opt is not None:oo.load_state_dict(copy.deepcopy(opt.state_dict()))
    mm.train();updates(mm,oo,bs[start:start+TRIAL]);counts+=TRIAL;maxop=max(maxop,r.opt_bytes(oo));v=b.evaluate(mm,probe)[0];ev+=len(probe);candidates.append((v,i,mm,oo))
   v,selected,m,opt=min(candidates,key=lambda a:(a[0],a[1]));hist.append(str(selected));traces.append({'step':start,'choice':selected,**{f'val_{i}':q for q,i,_,_ in candidates}});del candidates
   m.train();updates(m,opt,bs[start+TRIAL:end]);counts+=end-start-TRIAL
  else:m.train();updates(m,opt,bs[start:end]);counts+=end-start
  maxop=max(maxop,r.opt_bytes(opt))
 return m,dict(sec=time.perf_counter()-t0,history=''.join(hist),update_evals=counts,probe_eval_batches=ev,optimizer_bytes_single=maxop,unique_train_tokens=len(bs)*b.B*b.T,processed_train_tokens=counts*b.B*b.T),traces
@torch.no_grad()
def verify_swap(base,slots,inputs):
 live=copy.deepcopy(base);live.eval();base.eval();old=base.state_dict();basez=[base(x) for x in inputs];ref={k:[m(x) for x in inputs] for k,(i,patch,m) in slots.items()};times=[];maxerr=0.;resterr=0.;ix=None
 for j in range(60):
  k=['numpy_docs','sklearn_code'][j%2];i,patch,m=slots[k];t=time.perf_counter_ns()
  if ix is not None:live.blocks[ix].load_state_dict(base.blocks[ix].state_dict())
  live.blocks[i].load_state_dict(patch);ix=i;times.append((time.perf_counter_ns()-t)/1e6)
  for x,z in zip(inputs,ref[k]):maxerr=max(maxerr,float((live(x)-z).abs().max()))
 live.blocks[ix].load_state_dict(base.blocks[ix].state_dict());assert all(torch.equal(v,live.state_dict()[k]) for k,v in old.items())
 for x,z in zip(inputs,basez):resterr=max(resterr,float((live(x)-z).abs().max()))
 assert maxerr==0 and resterr==0
 return dict(swap_max_error=maxerr,restore_max_error=resterr,swap_count=60,swap_ms_median=float(np.median(times)),swap_ms_p10=float(np.quantile(times,.1)),swap_ms_p90=float(np.quantile(times,.9)),slot_bytes=sum(sum(p.numel()*p.element_size() for p in patch.values()) for i,patch,m in slots.values()),base_bytes=sum(p.numel()*p.element_size() for p in base.parameters()),logits_compared=60*sum(z.numel() for z in basez),restore_logits=sum(z.numel() for z in basez))
def main():
 start=time.perf_counter();old,oi=b.corpus();new={k:r.new_corpus(pkg,kind)[0] for k,pkg,kind in [('numpy_docs','numpy','docs'),('sklearn_code','sklearn','code')]};rows=[];routes=[];swaps=[]
 for seed in r.SEEDS:
  base=b.LM();base.load_state_dict(torch.load(R/f'dense_{seed}.pt',map_location='cpu',weights_only=True)['state_dict']);base.eval();oval=b.batches(old['val'],seed+900,24);otest=b.batches(old['test'],seed+901,48);slots={}
  for di,(domain,data) in enumerate(new.items()):
   bs=b.batches(data['train'],seed+1000+di*100,r.STEPS);val=b.batches(data['val'],seed+3000+di*100,24);test=b.batches(data['test'],seed+4000+di*100,48);probe=b.batches(data['val'],seed+5000+di*100,8);bm=r.eval_pair(base,val,test,oval,otest)
   modes=['trial_fixed','trial_dynamic'];random.Random(seed+di).shuffle(modes)
   for mode in modes:
    m,st,tr=trial_train(base,mode,bs,probe);met=r.eval_pair(m,val,test,oval,otest);row=dict(seed=seed,domain=domain,mode=mode,**st,**met,delta_old_nll=met['old_test_nll']-bm['old_test_nll'],target_ppl=math.exp(met['test_nll']));rows.append(row);routes += [dict(seed=seed,domain=domain,mode=mode,**t) for t in tr];print(row,flush=True)
    if mode=='trial_fixed':
     i=int(st['history']);patch=copy.deepcopy(m.blocks[i].state_dict());assert all(torch.equal(v,m.state_dict()[k]) for k,v in base.state_dict().items() if not k.startswith(f'blocks.{i}.'));torch.save(dict(block=i,state_dict=patch),R/f'slot_{domain}_{seed}.pt');slots[domain]=(i,patch,m.eval())
  ins=[otest[0][0],b.batches(new['numpy_docs']['test'],seed+999,1)[0][0],b.batches(new['sklearn_code']['test'],seed+999,1)[0][0]];s=verify_swap(base,slots,ins);swaps.append(dict(seed=seed,**s));print('swap',swaps[-1],flush=True)
  r.save('trial.csv',rows);r.save('trial_routing.csv',routes);r.save('swaps.csv',swaps)
 print('DONE',time.perf_counter()-start,flush=True)
if __name__=='__main__':main()
