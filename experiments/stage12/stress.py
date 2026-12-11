import experiment as e
from experiment import *

def attn_stress(seed):
 g=torch.Generator().manual_seed(seed);rows=[];checks=[]
 with torch.no_grad():
  for mode,nq,nk in [('prefill',128,128),('prefill',512,512),('prefill',1024,1024),('prefill',2048,2048),('decode',1,2048),('decode',1,8192)]:
   q=torch.randn((1,4,nq,64),generator=g);k=torch.randn((1,4,nk,64),generator=g);v=torch.randn(k.shape,generator=g);off=nk-nq
   fs={'dense':lambda:dense(q,k,v,off),'sdpa':lambda:sdpa(q,k,v,off),'row128':lambda:row_chunk(q,k,v,off),'online128':lambda:online(q,k,v,off)};ref=fs['dense']();ts=timed(fs,repeats=7,warm=1,seed=seed)
   for method,fn in fs.items():
    err=float((fn()-ref).abs().max());assert err<2e-5,(mode,nk,method,err)
    elems={'dense':4*nq*nk,'row128':4*min(nq,128)*nk,'online128':4*min(nq,128)*min(nk,128),'sdpa':None}[method]
    rows.append(dict(seed=seed,mode=mode,nq=nq,nk=nk,H=4,d=64,method=method,max_error=err,score_tile_bytes=4*elems if elems is not None else '',**ts[method]))
  for dtype in (torch.float32,torch.float64):
   for nq,nk in ((1,17),(7,7),(7,23),(129,129),(129,151)):
    for scale in (1.,10.,100.):
     q=torch.randn(1,2,nq,16,generator=g,dtype=dtype)*scale;k=torch.randn(1,2,nk,16,generator=g,dtype=dtype)*scale;v=torch.randn(k.shape,generator=g,dtype=dtype)
     ref=dense(q,k,v,nk-nq);z=online(q,k,v,nk-nq,17,13);err=float((ref-z).abs().max());assert torch.isfinite(z).all();assert err<(3e-4 if dtype==torch.float32 else 1e-9),(nq,nk,scale,err)
     checks.append(dict(seed=seed,dtype=str(dtype),nq=nq,nk=nk,scale=scale,max_error=err))
 save(f'attention_stress_{seed}.csv',rows);save(f'attention_checks_{seed}.csv',checks)
 print('attention DONE',seed,flush=True)

def ce_checks():
 rows=[]
 for dtype in (torch.float32,torch.float64):
  for n,d,v in ((7,5,11),(65,19,519),(129,48,2048)):
   for scale in (1.,10.):
    g=torch.Generator().manual_seed(n);h=torch.randn(n,d,generator=g,dtype=dtype)*scale;w=torch.randn(v,d,generator=g,dtype=dtype);y=torch.randint(v,(n,),generator=g);res={}
    for method in ('dense','vocab512','token64'):
     x=h.clone().requires_grad_();a=w.clone().requires_grad_();loss=ce(x,a,y,method);gh,gw=torch.autograd.grad(loss,(x,a));res[method]=(loss.detach(),gh,gw)
    for k,r in res.items():
     dif=[float((x-y).abs().max()) for x,y in zip(r,res['dense'])];tol=3e-5 if dtype==torch.float32 else 1e-10;assert max(dif)<tol,(dtype,n,k,dif)
     rows.append(dict(dtype=str(dtype),N=n,D=d,V=v,scale=scale,method=k,loss_error=dif[0],hidden_grad_error=dif[1],weight_grad_error=dif[2]))
 save('ce_checks.csv',rows)
 print('ce checks DONE',flush=True)

def head_stress():
 rows=[]
 for n,v,d in ((384,2048,48),(512,8192,128),(512,32768,128)):
  g=torch.Generator().manual_seed(n+v);h=torch.randn(n,d,generator=g,requires_grad=True);w=(torch.randn(v,d,generator=g)/math.sqrt(d)).requires_grad_();y=torch.randint(v,(n,),generator=g)
  def call(k):
   loss=ce(h,w,y,k);a,c=torch.autograd.grad(loss,(h,w));return loss.detach(),a,c
  ref=call('dense');methods=['dense','vocab512','token64'];ts=timed({k:lambda k=k:call(k) for k in methods},repeats=7,warm=1,seed=n)
  for k in methods:
   err=[float((a-b).abs().max()) for a,b in zip(call(k),ref)];assert max(err)<2e-5,(k,err)
   tile=n*v if k=='dense' else n*min(v,512) if k=='vocab512' else min(n,64)*v
   rows.append(dict(N=n,V=v,D=d,method=k,one_logit_tile_bytes=tile*4,loss_error=err[0],hidden_grad_error=err[1],weight_grad_error=err[2],**ts[k]))
  print('head stress',n,v,flush=True)
 save('head_stress.csv',rows)

def memory_worker(task,method,rep):
 # Fresh process per run. Baseline RSS high-water mark after a small warmup and input allocation.
 g=torch.Generator().manual_seed(1234)
 if task=='attention':
  with torch.no_grad():
   z=torch.randn(1,4,32,64,generator=g);sdpa(z,z,z,0);dense(z,z,z,0);row_chunk(z,z,z,0);online(z,z,z,0);del z
   q=torch.randn(1,4,2048,64,generator=g);k=torch.randn(q.shape,generator=g);v=torch.randn(q.shape,generator=g)
   start=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
   fn={'dense':dense,'sdpa':sdpa,'row128':row_chunk,'online128':online}[method];r=fn(q,k,v,0)
   assert torch.isfinite(r).all()
 else:
  x=torch.randn(8,16,generator=g,requires_grad=True);w=torch.randn(32,16,generator=g,requires_grad=True);y=torch.randint(32,(8,),generator=g)
  for m in ('dense','vocab512','token64'):torch.autograd.grad(ce(x,w,y,m),(x,w))
  del x,w,y
  x=torch.randn(512,128,generator=g,requires_grad=True);w=(torch.randn(32768,128,generator=g)/math.sqrt(128)).requires_grad_();y=torch.randint(len(w),(len(x),),generator=g)
  start=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
  r=torch.autograd.grad(ce(x,w,y,method),(x,w));assert all(torch.isfinite(a).all() for a in r)
 end=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
 print(json.dumps(dict(task=task,method=method,rep=rep,initial_peak_kib=start,final_peak_kib=end,additional_peak_kib=end-start)))

if __name__=='__main__':
 if sys.argv[1]=='attention':attn_stress(int(sys.argv[2]))
 elif sys.argv[1]=='head':ce_checks();head_stress()
 elif sys.argv[1]=='memory':memory_worker(sys.argv[2],sys.argv[3],int(sys.argv[4]))
