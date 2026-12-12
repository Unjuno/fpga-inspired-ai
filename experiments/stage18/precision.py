from run import *
from collections import defaultdict

@torch.no_grad()
def quant(x,bits):
 lim=(1<<(bits-1))-1;s=(x.abs().amax(-1,keepdim=True)/lim).clamp_min(1e-12);q=(x/s).round().clamp(-lim,lim).to(torch.int8)
 if bits==8:return q,s
 u=(q.to(torch.int16)+8).to(torch.uint8);packed=u[...,0::2]|(u[...,1::2]<<4);return packed,s

def dequant(q,s,bits):
 if bits==8:return q.float()*s
 lo=(q&15).to(torch.int8)-8;hi=(q>>4).to(torch.int8)-8;return torch.stack((lo,hi),-1).flatten(-2).float()*s

def newbuf(b,t,bits):
 if bits==32:return torch.empty(b,G,t,DH),None
 return torch.empty(b,G,t,DH if bits==8 else DH//2,dtype=torch.int8 if bits==8 else torch.uint8),torch.empty(b,G,t,1)

def pack_insert(x,buf,bits,offset):
 v,s=buf;t=x.shape[2]
 if bits==32:
  v[:,:,offset:offset+t].copy_(x);return v[:,:,:offset+t]
 q,scale=quant(x,bits);v[:,:,offset:offset+t].copy_(q);s[:,:,offset:offset+t].copy_(scale);return dequant(v[:,:,:offset+t],s[:,:,:offset+t],bits)

def apply_quant(x,bits):return x if bits==32 else dequant(*quant(x,bits),bits)

class QAtt(Att):
 def aggregates(self,x,cache=None,offset=0):
  b,t,_=x.shape;q,k,v=self.project(x,offset)
  if cache is None:k=apply_quant(k,self.kbits);v=apply_quant(v,self.vbits)
  else:k=pack_insert(k,cache[0],self.kbits,offset);v=pack_insert(v,cache[1],self.vbits,offset)
  if t==1:
   qg=q.reshape(b,G,H//G,DH);a=((qg@k.transpose(-1,-2))*DH**-.5).softmax(-1)@v;a=a.reshape(b,H,1,DH)
  else:
   mask=(torch.arange(offset+t)[None,:]<=torch.arange(offset,offset+t)[:,None]) if offset>0 else None
   a=F.scaled_dot_product_attention(q,k,v,attn_mask=mask,is_causal=offset==0,scale=DH**-.5,enable_gqa=True)
  return a.transpose(1,2)
class QLM(LM):
 def caches(self,b,t):return [(newbuf(b,t,a.att.kbits),newbuf(b,t,a.att.vbits)) for a in self.blocks]
@torch.no_grad()
def convert(m,layout):
 z=packed(m,'group');z.__class__=QLM
 for i,b in enumerate(z.blocks):b.att.__class__=QAtt;b.att.kbits,b.att.vbits=layout[2*i:2*i+2]
 return z

def bytecount(cache):return sum(v.numel()*v.element_size()+(0 if s is None else s.numel()*s.element_size()) for l in cache for v,s in l)
@torch.no_grad()
def verify(m,x,seed,name):
 f=m(x);cc=m.caches(len(x),x.shape[1]);m(x[:,:-1],cc);o=m(x[:,-1:],cc,x.shape[1]-1);ce=(o-f[:,-1:]).abs().max().item();xx=x.clone();xx[:,32:]=torch.randint(V,xx[:,32:].shape);ca=(m(xx)[:,:32]-f[:,:32]).abs().max().item();mis=(o.argmax(-1)!=f[:,-1:].argmax(-1)).sum().item();return dict(seed=seed,mode=name,cache_error=ce,causal_error=ca,argmax=mis,pass_tol=int(max(ce,ca)<1e-4))
@torch.no_grad()
def bench_q(models,seed):
 rows=[];rng=random.Random(seed+81);g=torch.Generator().manual_seed(seed+719)
 for B,T in [(1,64),(4,64),(4,1024)]:
  x=torch.randint(V,(B,T+1),generator=g);c={n:m.caches(B,T+1) for n,m in models.items()};sizes={n:bytecount(v) for n,v in c.items()}
  for n,m in models.items():m(x[:,:T],c[n],last=True)
  for _ in range(4):
   for n,m in models.items():m(x[:,T:],c[n],T,last=True)
  for rep in range(25):
   names=list(models);rng.shuffle(names)
   for n in names:
    t=time.perf_counter_ns();models[n](x[:,T:],c[n],T,last=True);ms=(time.perf_counter_ns()-t)/1e6;rows.append(dict(seed=seed,mode=n,B=B,T=T,rep=rep,ms=ms,cache_bytes=sizes[n]))
 return rows

def main(seed):
 data,info,_=corpus();torch.manual_seed(seed);m=LM()
 if seed==1801:m.load_state_dict(torch.load(R/'dense_1801.pt',weights_only=True));train_s=0.
 else:train_s=train(m,batches(data['train'],seed+10000,280))
 val=batches(data['val'],18300,12);test=batches(data['test'],18400,24);base=convert(m,(32,)*6);bval=evaluate(base,val);btest=evaluate(base,test);old=next(r for r in csv.DictReader(open(R/f'quality_{seed}.csv')) if r['mode']=='dense');replay_delta=btest-float(old['test_nll']);assert abs(replay_delta)<1e-5,replay_delta
 start=time.perf_counter();loc=[]
 for j in range(6):
  layout=[8]*6;layout[j]=4;v=evaluate(convert(m,layout),val);loc.append(dict(seed=seed,index=j,layer=j//2,kind='K' if j%2==0 else 'V',val_nll=v))
 chosen=sorted(range(6),key=lambda j:loc[j]['val_nll'])[:3];allocation=tuple(4 if j in chosen else 8 for j in range(6));alloc_s=time.perf_counter()-start
 layouts={'dense':(32,)*6,'all8':(8,)*6,'all4':(4,)*6,'k8v4':(8,4)*3,'k4v8':(4,8)*3,'allocated':allocation};models={n:convert(m,l) for n,l in layouts.items()};start=time.perf_counter();uniform=min(('k8v4','k4v8'),key=lambda n:evaluate(models[n],val));uniform_s=time.perf_counter()-start
 rows=[];aud=[];x=test[0][0]
 for name,z in models.items():
  n=evaluate(z,test);rows.append(dict(seed=seed,mode=name,layout='-'.join(map(str,layouts[name])),uniform_selected=uniform,test_nll=n,delta_nll=n-btest,val_nll=evaluate(z,val),ppl=math.exp(n),bytes_per_token=bytecount(z.caches(1,1)),alloc_s=alloc_s,uniform_s=uniform_s,replay_delta=replay_delta,train_s=train_s));aud.append(verify(z,x,seed,name))
 # Exhaustive representable signed 4-bit roundtrip (symmetric levels -7..7).
 xx=torch.arange(-7,8,dtype=torch.float32);xx=torch.cat((xx,torch.tensor([7.]))).reshape(1,1,1,16);q,s=quant(xx,4);assert torch.equal(dequant(q,s,4),xx)
 assert all(a['pass_tol'] for a in aud),aud;write_csv(f'precision_quality_{seed}.csv',rows);write_csv(f'precision_local_{seed}.csv',loc);write_csv(f'precision_audit_{seed}.csv',aud);print('quality',seed,allocation,uniform,[(r['mode'],round(r['delta_nll'],6)) for r in rows],flush=True);write_csv(f'precision_timing_{seed}.csv',bench_q(models,seed));print('done',seed,flush=True)
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--seed',type=int,required=True);main(p.parse_args().seed)
