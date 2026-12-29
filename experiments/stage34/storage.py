import glob,json,prior,collections
def exact(d,B,t,n,m,r):
 x=n*B*(t+1)*8+4
 if r=='checkpoint':return x+m*t*(8192+12+24*d-(8 if m==1 else 0))
 return x+589824+m*t*(8192+28+469*d//2-(48*d if r=='selective' else 0)+(8 if m>1 else 0))
def check(rows):
 old=[];new=[];cnt=collections.Counter()
 for r in rows:
  d,B,t=(r['width'],r['batch'],r['seq']) if 'width' in r else (*map(int,r['workload'][1:].split('b')),128)
  mb=r['microbatch'];assert len(r['saved_bytes'])==(B+mb-1)//mb
  for i,v in enumerate(r['saved_bytes']):
   m=min(mb,B-i*mb);a=(d,B,t,r['steps'],m,r['route'])
   old.append(prior.saved(*a)-v);new.append(exact(*a)-v)
   if new[-1]:cnt[(r['route'],m,new[-1])]+=1
 print(len(rows),len(new),max(map(abs,old)),max(map(abs,new)),new.count(0),cnt.most_common(5))
if __name__=='__main__':
 check(json.load(open('history.json')))
 check([json.load(open(f)) for f in glob.glob('run_*.json')])
