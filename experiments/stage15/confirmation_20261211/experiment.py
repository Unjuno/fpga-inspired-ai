#!/usr/bin/env python3
"""Stage 15: progressive circuit reconfiguration during language-model training."""
import scale as s
from scale import e,b,c,torch,np,F,nn,math,time,copy,json,random,sys
from pathlib import Path
import argparse,csv,platform
from threadpoolctl import threadpool_info
R=Path(__file__).resolve().parent
STEPS=120;T=64;B=2;V=2048
METHODS=['dense','narrow','mapped_scratch','late','progressive','guarded']
def params(m):return sum(p.numel() for p in m.parameters())
def topology(m):return ''.join('D' if x.att.mode=='mha' else 'R' for x in m.blocks)+'/'+''.join('L' if isinstance(x.ff,b.Aff) else 'F' for x in m.blocks)
def costs(m,D):
    am=sum(4*D*D if x.att.mode=='mha' else 2*D*D+3*D*(D//4) for x in m.blocks)
    fm=sum(2*D*(D//4 if isinstance(x.ff,b.Aff) else x.ff.up.out_features) for x in m.blocks)
    return am+fm+V*D+len(m.blocks)*D*(T+1),sum(x.att.cdim for x in m.blocks)*256*4
def save(name,rows):
    if not rows:return
    with (R/name).open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
@torch.no_grad()
def collect(m,cal,D,N):
    m.eval();xs={};hooks=[]
    for i,bl in enumerate(m.blocks):
        if i>=N//3 and isinstance(bl.ff,b.FF):
            xs[i]=[]
            def hook(mod,args,i=i):xs[i].append(args[0].reshape(-1,D).detach())
            hooks.append(bl.ff.register_forward_pre_hook(hook))
    if hooks:
        for x,_ in cal:m(x)
    for h in hooks:h.remove()
    return {i:torch.cat(v) for i,v in xs.items()}
@torch.no_grad()
def replacement(m,indices,xs,D,N):
    r=D//4;rep={};errors=[]
    for i in indices:
        bl=m.blocks[i];old=bl.att;assert old.mode=='mha'
        a=e.Att(old,f'r{r}');a.proj=old.proj
        w=old.qkv.weight[D:];rel=((a.up.weight@a.down.weight-w).norm()/w.norm().clamp_min(1e-12)).item()
        f=bl.ff;rmse=None
        if i>=N//3:
            x=xs[i];y=f(x);xm=x.mean(0);ym=y.mean(0);xc=x-xm;yc=y-ym
            wfit=torch.linalg.solve(xc.T@xc+torch.eye(D)*.01,xc.T@yc).T
            u,ss,vh=torch.linalg.svd(wfit,full_matrices=False);f=b.Aff()
            f.a.weight.copy_(vh[:r]);f.b.weight.copy_(u[:,:r]*ss[:r]);f.b.bias.copy_(ym-f.b.weight@(f.a.weight@xm))
            rmse=(f(x)-y).square().mean().sqrt().item()
        rep[i]=(a,f);errors.append((rel,rmse))
    return rep,errors
def swap(m,rep):
    old={i:(m.blocks[i].att,m.blocks[i].ff) for i in rep}
    for i,(a,f) in rep.items():m.blocks[i].att=a;m.blocks[i].ff=f
    return old
def reset(m,opt,lr):
    new=torch.optim.AdamW(m.parameters(),lr=lr,weight_decay=.01);retained=nt=0
    for p in m.parameters():
        if p in opt.state:new.state[p]=opt.state[p];retained+=p.numel();nt+=1
    return new,retained,nt

def run(D,N,seed,data,methods):
    s.cfg(D,N);base=s.scratch(D,N,'dense',seed);mapped=s.scratch(D,N,'mapped',seed+101)
    with torch.no_grad():
        st=base.state_dict()
        for k,v in mapped.state_dict().items():
            if k in st and v.shape==st[k].shape:v.copy_(st[k])
    target=params(mapped);target_top=topology(mapped)
    cnt=lambda w:(V+256)*w+2*w+N*(8*w*w+11*w)
    narrow=min(range(4,D+1,4),key=lambda w:abs(cnt(w)-target))
    tr=s.batch(data['train'],seed+10,STEPS);cal=s.batch(data['train'],seed+40,4)
    gate=s.batch(data['val'],seed+20,4);monitor=s.batch(data['val'],seed+21,8);test=s.batch(data['test'],seed+30,32)
    groups=[tuple(range(j*N//3,(j+1)*N//3)) for j in range(3)]
    # Common disposable warm-up: load AdamW/SDPA and allocator before timed trials.
    s.cfg(D,N);warm=copy.deepcopy(base);wo=torch.optim.AdamW(warm.parameters(),lr=.002,weight_decay=.01)
    for x,y in tr[:3]:
        wo.zero_grad(set_to_none=True);F.cross_entropy(warm(x).reshape(-1,V),y.flatten()).backward();wo.step()
    del warm,wo
    order=list(METHODS);random.Random(seed).shuffle(order)
    for mode in order:
        if mode not in methods:continue
        rows=[];events=[];curves=[];audits=[];timing=[]
        d=narrow if mode=='narrow' else D;s.cfg(d,N)
        m=s.scratch(d,N,'dense',seed) if mode=='narrow' else copy.deepcopy(mapped if mode=='mapped_scratch' else base)
        if mode=='narrow':assert params(m)==cnt(d)
        torch.manual_seed(seed+1000);ts=time.perf_counter();opt=torch.optim.AdamW(m.parameters(),lr=.002,weight_decay=.01);setup=time.perf_counter()-ts
        train_sec=0.;convert_sec=0.;mac=0;done=set();accepted=rejected=0
        for step,(x,y) in enumerate(tr,1):
            lr=.002 if step<=96 else .001
            for g in opt.param_groups:g['lr']=lr
            mac+=costs(m,d)[0]*y.numel();m.train();ts=time.perf_counter();opt.zero_grad(set_to_none=True);loss=F.cross_entropy(m(x).reshape(-1,V),y.flatten());loss.backward();torch.nn.utils.clip_grad_norm_(m.parameters(),1.);opt.step();train_sec+=time.perf_counter()-ts
            active=(mode=='late' and step==96) or (mode=='progressive' and step in (24,48,72)) or (mode=='guarded' and step in (24,48,72,96) and len(done)<3)
            if active:
                ts=time.perf_counter();before=e.evaluate(m,gate)[0];xs=collect(m,cal,D,N)
                choices=[tuple(range(N))] if mode=='late' else [groups[3-step//24]] if mode=='progressive' else [g for g in groups if g not in done]
                candidates=[]
                for ids in choices:
                    rep,err=replacement(m,ids,xs,D,N);old=swap(m,rep);score=e.evaluate(m,gate)[0];swap(m,old);candidates.append((score,ids,rep,err))
                score,ids,rep,err=min(candidates,key=lambda v:(v[0],v[1]));ok=mode!='guarded' or score-before<=.05
                rollback=abs(e.evaluate(m,gate)[0]-before);assert rollback<1e-9
                retained=nt=0
                if ok:
                    swap(m,rep);opt,retained,nt=reset(m,opt,lr);done.update(g for g in groups if set(g)<=set(ids));accepted+=1
                    assert abs(e.evaluate(m,gate)[0]-score)<1e-9
                    assert set(opt.state)<=set(m.parameters())
                else:rejected+=1
                dt=time.perf_counter()-ts;convert_sec+=dt
                for sc,ii,_,errs in candidates:
                    ff=[z[1] for z in errs if z[1] is not None]
                    events.append(dict(D=D,N=N,seed=seed,method=mode,step=step,layers=':'.join(map(str,ii)),gate_before=before,gate_after=sc,delta=sc-before,selected=int(ii==ids),accepted=int(ii==ids and ok),event_sec=dt,topology_after=topology(m),kv_rel_error_mean=float(np.mean([z[0] for z in errs])),ff_cal_rmse_mean=float(np.mean(ff)) if ff else ''))
                audits.append(dict(D=D,N=N,seed=seed,method=mode,step=step,rollback_nll_error=rollback,accepted=int(ok),retained_state_tensors=nt,retained_state_params=retained))
            if step in (24,48,72,96,120):
                ev=e.evaluate(m,monitor)[0];curves.append(dict(D=D,N=N,seed=seed,method=mode,step=step,val_nll=ev,elapsed_sec=setup+train_sec+convert_sec,topology=topology(m),params=params(m),cum_forward_mac=mac))
        nll,acc,nt=e.evaluate(m,test);fm,kv=costs(m,d)
        row=dict(D=D,N=N,seed=seed,method=mode,actual_D=d,steps=STEPS,train_tokens=STEPS*B*T,test_tokens=nt,test_nll=nll,test_ppl=math.exp(nll),test_acc=acc,params=params(m),target_params=target,topology=topology(m),target_attained=int(topology(m)==target_top and params(m)==target),kv_bytes_256=kv,forward_mac_per_token=fm,cum_forward_mac=mac,setup_sec=setup,train_sec=train_sec,conversion_sec=convert_sec,total_sec=setup+train_sec+convert_sec,accepted_events=accepted,rejected_events=rejected)
        rows.append(row);print('RESULT',D,seed,mode,'PPL',round(row['test_ppl'],3),'sec',round(row['total_sec'],3),'conv',round(convert_sec,3),topology(m),flush=True)
        if D==168 and seed==1501 and mode in ('dense','progressive','guarded'):
            torch.save(dict(D=d,N=N,topology=topology(m),state=m.state_dict()),R/f'{mode}_{D}_{seed}.pt')
        x=s.batch(data['test'],seed+50,1,1,64)[0][0]
        with torch.no_grad():
            m.eval();fn=e.make_decode(m,x);z=fn();ref=m(x)[:,-1:];err=(z-ref).abs().max().item();assert err<2e-4,(mode,err)
            for kind,res in c.timed({'prefill':lambda:m(x),'decode':fn},repeats=15,warm=3,seed=seed).items():timing.append(dict(D=D,N=N,seed=seed,method=mode,T=64,B=1,kind=kind,logit_error=err,argmax_match=int(torch.equal(z.argmax(-1),ref.argmax(-1))),**res))
        for name,rs in [('raw',rows),('events',events),('curve',curves),('audit',audits),('timings',timing)]:save(f'{name}_{D}_{seed}_{mode}.csv',rs)

def aggregate():
    for name in ('raw','events','curve','audit','timings'):
        rows=[]
        for p in sorted(R.glob(f'{name}_*_*.csv')):
            with p.open() as f:rows.extend(csv.DictReader(f))
        save(name+'.csv',rows)
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--sizes',nargs='+',type=int,default=[168,288]);ap.add_argument('--seeds',nargs='+',type=int,default=[1501,1502,1503]);ap.add_argument('--methods',nargs='+',default=METHODS);args=ap.parse_args()
    start=time.perf_counter();data=c.read_data()
    env=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cpu=next(l.split(':',1)[1].strip() for l in Path('/proc/cpuinfo').read_text().splitlines() if l.startswith('model name')),platform=platform.platform(),threads=torch.get_num_threads(),threadpools=threadpool_info(),dtype='float32',clock='uncontrolled',tokens={k:len(v) for k,v in data.items()})
    (R/'environment.json').write_text(json.dumps(env,indent=2))
    for D in args.sizes:
        for seed in args.seeds:run(D,3 if D==168 else 6,seed,data,args.methods);aggregate()
    print('DONE',time.perf_counter()-start,flush=True)
