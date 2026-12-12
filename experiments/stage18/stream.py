from precision import *
import ctypes, subprocess
LIB=R/'stream.so'

def build():
 subprocess.run(['g++','-std=c++17','-O3','-mavx2','-mfma','-shared','-fPIC',str(R/'stream.cpp'),'-o',str(LIB)],check=True)
lib=None
def loadlib():
 global lib
 lib=ctypes.CDLL(str(LIB));lib.stream_attention.argtypes=[ctypes.c_void_p]*6+[ctypes.c_int]*6;lib.stream_attention.restype=ctypes.c_int

def store(x,buf,bits,offset):
 v,s=buf
 if bits==32:v[:,:,offset:offset+1].copy_(x)
 else:
  q,sc=quant(x,bits);v[:,:,offset:offset+1].copy_(q);s[:,:,offset:offset+1].copy_(sc)
def ptr(x):return x.data_ptr() if x is not None else 0
class StreamAtt(QAtt):
 def aggregates(self,x,cache=None,offset=0):
  if x.shape[1]!=1 or cache is None:return super().aggregates(x,cache,offset)
  b=x.shape[0];q,k,v=self.project(x,offset);store(k,cache[0],self.kbits,offset);store(v,cache[1],self.vbits,offset);q=q.contiguous();o=torch.empty_like(q);kb,ks=cache[0];vb,vs=cache[1]
  assert all(y is None or y.is_contiguous() for y in [kb,ks,vb,vs]);rc=lib.stream_attention(ptr(q),ptr(kb),ptr(vb),ptr(ks),ptr(vs),ptr(o),b,G,offset+1,kb.shape[2],self.kbits,self.vbits)
  if rc:raise RuntimeError(f'stream_attention {rc}')
  return o.transpose(1,2)
@torch.no_grad()
def stream_convert(m,layout):
 z=convert(m,layout)
 for b in z.blocks:b.att.__class__=StreamAtt
 return z
@torch.no_grad()
def run_stream():
 build();loadlib();torch.manual_seed(1801);m=LM();m.load_state_dict(torch.load(R/'dense_1801.pt',weights_only=True));m.eval();data,_,_=corpus();test=batches(data['test'],18400,24)
 layouts={'fp32':(32,)*6,'int8':(8,)*6,'int4':(4,)*6,'mixed':(8,4)*3};models={};aud=[];gen=torch.Generator().manual_seed(1801+429)
 for name,l in layouts.items():
  models['torch_'+name]=convert(m,l);models['cpp_'+name]=stream_convert(m,l)
  a=models['torch_'+name];z=models['cpp_'+name]
  x=test[0][0];v=verify(z,x,1801,'cpp_'+name);aud.append(dict(mode=name,B=x.shape[0],T=x.shape[1],error=v['cache_error'],argmax=v['argmax'],kind='full-vs-cache'))
  for B,T in [(1,64),(4,64),(4,256),(4,1024)]:
   x=torch.randint(V,(B,T+1),generator=gen);ac=a.caches(B,T+1);zc=z.caches(B,T+1);a(x[:,:T],ac,last=True);z(x[:,:T],zc,last=True);ar=a(x[:,T:],ac,T,last=True);zr=z(x[:,T:],zc,T,last=True);err=float((ar-zr).abs().max());aud.append(dict(mode=name,B=B,T=T,error=err,argmax=int((ar.argmax(-1)!=zr.argmax(-1)).sum()),kind='torch-vs-cpp'))
 assert all(r['error']<1e-4 for r in aud),aud;write_csv('stream_audit.csv',aud);print('audit max',max(r['error'] for r in aud),'mismatch',sum(r['argmax'] for r in aud),flush=True)
 rows=[]
 for rnd in range(3):
  rng=random.Random(1901+rnd)
  for B,T in [(1,64),(4,64),(4,1024)]:
   x=torch.randint(V,(B,T+1),generator=gen);c={n:z.caches(B,T+1) for n,z in models.items()};sizes={n:bytecount(v) for n,v in c.items()}
   for n,z in models.items():z(x[:,:T],c[n],last=True)
   for _ in range(4):
    for n,z in models.items():z(x[:,T:],c[n],T,last=True)
   for rep in range(50):
    names=list(models);rng.shuffle(names)
    for n in names:
     t=time.perf_counter_ns();models[n](x[:,T:],c[n],T,last=True);ms=(time.perf_counter_ns()-t)/1e6;rows.append(dict(round=rnd,mode=n,B=B,T=T,rep=rep,ms=ms,cache_bytes=sizes[n]))
  print('round',rnd,'done',flush=True)
 write_csv('stream_timing.csv',rows)
 (R/'stream_env.json').write_text(json.dumps({'compiler':subprocess.check_output(['g++','--version'],text=True).splitlines()[0],'flags':'-std=c++17 -O3 -mavx2 -mfma -shared -fPIC','cpu':next(s.split(':',1)[1].strip() for s in open('/proc/cpuinfo') if s.startswith('model name')),'affinity':sorted(os.sched_getaffinity(0)),'torch':torch.__version__,'threads':torch.get_num_threads(),'clock':'uncontrolled','checkpoint':'dense_1801.pt'},indent=2))
if __name__=='__main__':run_stream()
