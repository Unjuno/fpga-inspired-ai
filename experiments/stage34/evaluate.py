from router import *
db=json.load(open('profiles.json'))
g=read('run_?_34105_*.json')
audit(g,[34105])
assert fit(read('run_?_3410[1-4]_*.json'))==db
out={};errors=[]
for k,row in db.items():
 test=g[k,34105];full=test['e'+str(row['shape'][1])]
 assert all(env(x)==row['env'] for x in test.values())
 assert choose(db,[0,0,0],row['env'],10**10)==None and choose(db,row['shape'],[],10**10)==None and choose(db,row['shape'],row['env'],1)==None
 for n,v in row['profiles'].items():
  r=test[n]
  errors.append(dict(shape=k,mode=n,actual=peak(r),old=v['old'],maximum=v['maximum'],median=v['median'],nll_gap=abs(r['nll']-full['nll'])))
for kind in ('old','median','maximum'):
 for margin in range(33):
  decisions=[];reg=[]
  for k,row in db.items():
   test=g[k,34105];full=test['e'+str(row['shape'][1])]
   for cap in row['caps']:
    n=choose(db,row['shape'],row['env'],cap,kind,margin)
    feasible=[sum(r['ns']) for r in test.values() if peak(r)<=cap and abs(r['nll']-full['nll'])<=.005]
    status='miss' if feasible else 'none'
    if n:
     r=test[n]
     if peak(r)>cap:status='breach'
     elif abs(r['nll']-full['nll'])>.005:status='quality'
     else:
      status='ok';reg.append(100*(sum(r['ns'])/min(feasible)-1))
    decisions.append([k,cap,n,status])
  summary=dict(collections.Counter(x[-1] for x in decisions))
  summary['regret']=st.median(reg) if reg else None
  summary['under']=sum(x['actual']>x[kind]+margin*Mi for x in errors)
  out[f'{kind}{margin}']=dict(summary=summary,decisions=decisions)
  if margin in (0,4,8,16):print(kind,margin,summary)
json.dump(out,open('decisions.json','w'))
json.dump(errors,open('errors.json','w'))
for kind in ('old','median','maximum'):
 e=[(x['actual']-x[kind])/Mi for x in errors];print(kind,st.median(map(abs,e)),max(e),min(e))
print('max NLL gap',max(x['nll_gap'] for x in errors))
