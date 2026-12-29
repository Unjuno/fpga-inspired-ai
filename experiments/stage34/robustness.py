from router import *
data=read('run_?_3410[1-4]_*.json')
audit(data,range(34101,34105))
results=[]
for k,(d,B,t) in shapes.items():
 for seed in range(34101,34105):
  others=[data[k,s] for s in range(34101,34105) if s!=seed]
  g=data[k,seed]
  for name,r in g.items():
   vals=[peak(z[name]) for z in others]
   results.append(dict(k=k,seed=seed,name=name,err=(peak(r)-max(vals))/Mi,spread=(max(vals+[peak(r)])-min(vals+[peak(r)]))/Mi))
print('leave one out',len(results),max(x['err'] for x in results),[sum(x['err']>m for x in results) for m in (0,4,8,16)])
json.dump(results,open('leaveout.json','w'))
db=json.load(open('profiles.json'))
confirm=read('run_?_34105_*.json')
out={}
for tag in ['old16','maximum8']:
 choices=json.load(open('decisions.json'))[tag]['decisions']
 slack=[(cap-peak(confirm[k,34105][n]))/Mi for k,cap,n,status in choices if n]
 out[tag]=[sum(s<v for s in slack) for v in range(33)]
 print(tag,'minimum slack',min(slack),'violations +0,4,8,16,32', [out[tag][i] for i in (0,4,8,16,32)])
json.dump(out,open('stress.json','w'))
