import json,glob,statistics as st,collections,math
from storage import exact
Mi=2**20
coef=json.load(open('coef.json'))
def read(pattern='run_*.json'):
 data={}
 for f in sorted(glob.glob(pattern)):
  r=json.load(open(f));k=r['workload'];s=r['seed'];key=r['route'][0]+str(r['microbatch'])
  g=data.setdefault((k,s),{})
  assert key not in g and len(r['ns'])==12 and r['peaks'][-1]<=peak(r),f
  g[key]=r
 return data
def peak(r):return max(r['peaks']+[r['after']['VmHWM']])
def forecast(dev,r):
 B=r['batch'];d=r['width'];t=r['seq'];m=r['microbatch'];route=r['route']
 lo=peak(dev['e1']);hi=peak(dev['e'+str(B)])
 return lo+(hi-lo)*(m-1)/(B-1)-coef['mem'].get(route,0)*(exact(d,B,t,12,m,'eager')-exact(d,B,t,12,m,route))
if __name__=='__main__':
 data=read();a=[]
 for (k,s),g in data.items():
  if s==34101:continue
  dev=data[k,34101]
  for name,r in g.items():
   a.append((k,name[0],bool(r['batch']%r['microbatch']),(peak(r)-forecast(dev,r))/Mi,(peak(r)-peak(dev[name]))/Mi,(peak(r)-max(r['peaks'][:4]))/Mi,name,s))
 for key in ['ABCDEF','esc',[False,True],['all']]:
  for v in key:
   b=[x for x in a if v=='all' or x[['ABCDEF','esc',[False,True],['all']].index(key)]==v]
   print(v,len(b),*[tuple(round(z,2) for z in [min(y),st.median(map(abs,y)),max(y),sum(t>16 for t in y),sum(t>0 for t in y)]) for y in zip(*[x[3:6] for x in b])])
 for i in [3,4,5]:print(max(a,key=lambda x:x[i]))
