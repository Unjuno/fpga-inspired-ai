from diagnose import *
import hashlib
raw=read('run_?_3410[1-4]_*.json')
rows=[];duplicates=[]
for f in glob.glob('expandB.log')+glob.glob('b?.log'):
 for l in open(f):
  a=l.split()
  if len(a)==7 and a[0]=='B':duplicates.append(a)
dups={tuple(x[:3]) for x in duplicates if sum(y[:3]==x[:3] for y in duplicates)>1}
print('duplicate keys',len(dups),max([max(int(x[4]) for x in duplicates if tuple(x[:3])==k)-min(int(x[4]) for x in duplicates if tuple(x[:3])==k) for k in dups],default=0)/Mi)
for (k,s),g in raw.items():
 for n,r in g.items():
  z=raw[k,34101];B=r['batch']
  rows.append(dict(shape=k,seed=s,mode=n,route=r['route'],mb=r['microbatch'],tail=B%r['microbatch'],max_bytes=peak(r),old_error_MiB=(peak(r)-forecast(z,r))/Mi,late_MiB=(peak(r)-max(r['peaks'][:4]))/Mi,final_gap_MiB=(peak(r)-r['after']['VmHWM'])/Mi,nll_gap=abs(r['nll']-g['e'+str(B)]['nll']),grad_rel=r['grad_rel']))
json.dump(rows,open('diagnostics.json','w'))
for col in ['late_MiB','final_gap_MiB','nll_gap','grad_rel']:
 v=[x[col] for x in rows];print(col,sum(z>0 for z in v),st.median(v),max(v))
for k in 'ABCDEF':
 for route in 'esc':
  a=[x for x in rows if x['shape']==k and x['mode'][0]==route and x['seed']!=34101]
  if a:print(k,route,len(a),round(st.median(abs(x['old_error_MiB']) for x in a),2),round(max(x['old_error_MiB'] for x in a),2),sum(x['old_error_MiB']>16 for x in a))
