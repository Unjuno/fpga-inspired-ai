import prior as p,json
Mi=2**20
def plan(k):
 dev={m:p.read(k,34101,m) for m in p.MODES}
 a={m:dict(peak=p.peak(r),time=p.secs(r)) for m,r in dev.items()}
 base={m:a[m] for m in ['full','m1']}
 r=dev['full']
 pred=p.forecasts(r['width'],r['batch'],r['seq'],12,base,p.MODES,json.load(open('coef.json')))
 guard=max(4*Mi,.18*abs(base['full']['peak']-base['m1']['peak']))
 out=[]
 for pct in range(80,101):
  cap=base['full']['peak']*pct/100
  for tag in ['fixed0','fixed4','fixed8','fixed16','fixed24','fixed32','shape','extra','all4','all16','m1']:
   probe=None
   margins={m:int(tag[5:])*Mi if tag.startswith('fixed') else 16*Mi if tag=='all16' else 4*Mi if m in base or tag.startswith('all') else guard for m in pred}
   f=a.copy() if tag.startswith('all') else pred.copy()
   if tag=='extra':
    near=[m for m in pred if m not in base and abs(pred[m]['peak']-cap)<=guard]
    if near:
     probe=min(near,key=lambda m:pred[m]['time']);f[probe]=a[probe];margins[probe]=4*Mi
   feasible=[m for m in f if f[m]['peak']+margins[m]<=cap and (tag!='m1' or m=='m1')]
   pick=min(feasible,key=lambda m:(f[m]['time'],m),default=None)
   out.append([pct,cap,tag,probe,pick])
 return dict(dev=a,pred=pred,plans=out)
if __name__=='__main__':json.dump({k:plan(k) for k in 'ABCDEF'},open('freeze.json','w'))
