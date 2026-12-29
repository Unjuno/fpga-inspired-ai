"""Stage34 CPU FP32 12-step, fixed model/data pipeline. No extrapolation."""
from diagnose import *
from pathlib import Path
shapes=dict(A=(96,12,96),B=(144,16,192),C=(192,10,64),D=(96,9,128),E=(96,18,64),F=(144,12,96))
def audit(data,seeds):
 assert set(data)=={(k,s) for k in shapes for s in seeds}
 for (k,s),g in data.items():
  d,B,t=shapes[k]
  assert set(g)=={z+str(i) for z in 'esc' for i in range(1,B+1)}
  for n,r in g.items():
   m=r['microbatch']
   assert (r['width'],r['batch'],r['seq'])==(d,B,t)
   assert r['route']==dict(e='eager',c='checkpoint',s='selective')[n[0]]
   assert r['saved_bytes']==[exact(d,B,t,12,min(m,B-i),r['route']) for i in range(0,B,m)]
   assert r['grad_rel']<1e-5 and math.isfinite(r['nll']) and r['steps']==12 and r['environment']['threads']==1
def env(r):
 e=r['environment']
 return [e[x] for x in ['cpu','torch','python','threads','clock']]
def repeats():
 seen={}
 for f in ["expandB.log","b2.log","b3.log","b4.log"]:
  for line in open(f):
   a=line.split()
   if len(a)==7 and a[0]=="B":
    seen.setdefault((a[0],int(a[1]),a[2]),[]).append(int(a[4]))
 return {key:max(v) for key,v in seen.items() if len(v)>1}
def fit(data):
 extra=repeats()
 audit(data,range(34101,34105))
 db={}
 for k,(d,B,t) in shapes.items():
  dev=data[k,34101];profiles={}
  for n,r in dev.items():
   rows=[data[k,i][n] for i in range(34101,34105)]
   assert all(env(a)==env(r) for a in rows)
   profiles[n]=dict(maximum=max(max(peak(x),extra.get((k,x["seed"],x["mode"]),0)) for x in rows),median=st.median(map(peak,rows)),ns=st.median(sum(x['ns']) for x in rows),old=forecast(dev,r),quality=max(abs(x['nll']-data[k,x['seed']]['e'+str(B)]['nll']) for x in rows))
  db[k]=dict(shape=[d,B,t],env=env(r),caps=[int(peak(dev['e'+str(B)])*i/100) for i in range(80,101)],profiles=profiles)
 return db
def choose(db,shape,environment,cap,kind='maximum',margin=8):
 if not isinstance(cap,int) or cap<=0 or margin<0:raise ValueError('invalid budget')
 for row in db.values():
  if row['shape']==list(shape) and row['env']==environment:
   options=[(v['ns'],n) for n,v in row['profiles'].items() if v['quality']<=.005 and v[kind]+margin*Mi<=cap]
   return min(options)[1] if options else None
 return None
if __name__=='__main__':
 db=fit(read('run_?_3410[1-4]_*.json'))
 Path('profiles.json').write_text(json.dumps(db,sort_keys=True))
