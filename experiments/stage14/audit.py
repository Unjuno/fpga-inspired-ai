from scale import *
import pandas as pd,glob,platform
from threadpoolctl import threadpool_info
# Read back saved states; verify causal isolation and numerical equivalence at multiple lengths.
checks=[]
for f in sorted(R.glob('*_168_1401.pt')):
 ck=torch.load(f,map_location='cpu',weights_only=True);D,N,mode=ck['D'],ck['N'],ck['mode'];m=scratch(D,N,mode,1401);m.load_state_dict(ck['state']);m.eval();g=torch.Generator().manual_seed(4477)
 with torch.no_grad():
  for T0 in (32,64,128,256):
   for j in range(4):
    x=torch.randint(0,V,(1,T0),generator=g);ref=m(x);z=e.make_decode(m,x)();err=float((z-ref[:,-1:]).abs().max());assert err<2e-4;alter=x.clone();cut=T0//2;alter[:,cut:]=torch.randint(0,V,(1,T0-cut),generator=g);causal=float((m(alter)[:,:cut]-ref[:,:cut]).abs().max());assert causal<2e-5;checks.append(dict(file=f.name,length=T0,trial=j,cache_error=err,causal_error=causal,argmax_match=int(torch.equal(z.argmax(-1),ref[:,-1:].argmax(-1)))))
c.save('audit.csv',checks)
for kind in ('raw','curve','timings','checks'):
 x=pd.concat([pd.read_csv(i) for i in sorted(glob.glob(str(R/(kind+'_*.csv'))))],ignore_index=True);x.to_csv(R/(kind+'.csv'),index=False)
x=pd.read_csv(R/'raw.csv');assert len(x)==46
for (d,seed),g in x.groupby(['D','seed']):
 a=g.set_index('name');assert a.loc['mapped','block_mac']==a.loc['uniform','block_mac'];assert a.loc['mapped','cache256_bytes']*8==a.loc['dense','cache256_bytes'];assert abs(a.loc['mapped','params']/a.loc['narrow_dense','params']-1)<.02;assert a.train_tokens.nunique()==1 and a.test_tokens.nunique()==1
out=dict(python=sys.version,torch=torch.__version__,numpy=np.__version__,cpu=next(x.split(':',1)[1].strip() for x in Path('/proc/cpuinfo').read_text().splitlines() if x.startswith('model name')),threads=torch.get_num_threads(),threadpools=threadpool_info(),runs=len(x),audit_cases=len(checks),audit_max_cache_error=max(x['cache_error'] for x in checks),audit_max_causal_error=max(x['causal_error'] for x in checks),audit_argmax_matches=sum(x['argmax_match'] for x in checks));(R/'environment.json').write_text(json.dumps(out,indent=2));print(out)
