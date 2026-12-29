import trial as q,json,random
data,manifest=q.s.s.corpus()
assert manifest==json.load(open('manifest.json'))
jobs=[]
for k,(d,B,t) in q.WORK.items():
 q.T.save(q.b.batches(data['train'],54105,12,B=B,T=t),f'input_{k}_34105.pt')
 for m in range(1,B+1):
  for r in 'esc':jobs.append([k,34105,r+str(m)])
random.Random(34105).shuffle(jobs)
json.dump(jobs,open('confirm.json','w'))
