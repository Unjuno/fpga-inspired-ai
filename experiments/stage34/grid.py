import trial as q,sys,os,json,random,traceback
from storage import exact
from pathlib import Path
q.T.optim.AdamW([q.T.zeros(1,requires_grad=True)],fused=True)
def cfg(k,m):return int(m[1:]),dict(e='eager',s='selective',c='checkpoint')[m[0]]
q.cfg=cfg
jobs=json.load(open(sys.argv[1]))
q.TEST=tuple(range(34102,34106))
q.MODES=tuple(set(m for k,s,m in jobs))
for k,seed,m in jobs[int(sys.argv[2])::9]:
 f=Path(f'run_{k}_{seed}_{m}.json')
 if f.exists():continue
 if os.fork()==0:
  try:q.run(k,seed,m)
  except BaseException:traceback.print_exc();os._exit(1)
  os._exit(0)
 assert os.wait()[1]==0
 r=json.load(open(f));d,B,t=q.WORK[k];mb,route=cfg(k,m)
 assert r['route']==route and r['microbatch']==mb
 assert r['saved_bytes']==[exact(d,B,t,12,min(mb,B-i),route) for i in range(0,B,mb)],r
 Path(f'state_{k}_{seed}_{m}.pt').unlink()
