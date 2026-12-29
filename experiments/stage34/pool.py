import sys,os,json
import trial as q
q.T.optim.AdamW([q.T.zeros(1,requires_grad=True)],fused=True)
cores=list(map(int,sys.argv[2:]))
for j in cores:
 if os.fork()==0:
  os.sched_setaffinity(0,{j})
  sys.argv=[sys.argv[0],sys.argv[1],str(j)]
  exec(open('grid.py').read())
  os._exit(0)
codes=[os.wait()[1] for _ in cores]
assert not any(codes),codes
