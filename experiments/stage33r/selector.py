"""Stage33R: static saved bytes; frozen two-anchor and exhaustive choices."""
import pathlib,json,math,statistics as st,time,sys
R=pathlib.Path(__file__).resolve().parent
WORK={'A':(96,12,96),'B':(144,16,192),'C':(192,10,64)}
MODES=('full','m1','m2','m4','m8','m4s','checkpoint');DEV=33101;TEST=(33102,33103);STEPS=4;GUARD=16*1024**2;CAPS=(.90,.85)
def saved(d,B,t,steps,mb,route):
 I=steps*B*(t+1)*8
 if route=='checkpoint':return I+4+mb*t*(4*2048+12+24*d)
 return I+587780+mb*t*(4*2048+44+int(234.5*d)-(48*d if route=='selective' else 0))
def cfg(B,m):return (B,'checkpoint') if m=='checkpoint' else (4,'selective') if m=='m4s' else (B if m=='full' else int(m[1:]),'eager')
def read(k,seed,m):return json.loads((R/f'run_{k}_{seed}_{m}.json').read_text())
def peak(r):return r['after']['VmHWM']
def secs(r):return sum(r['ns'])/1e9
def hist():
 rows=json.loads((R/'historical.json').read_text());assert len(rows)==110
 return rows

def coefficients():
 rows=hist();a={(r['workload'],r['seed'],r['mode']):r for r in rows if r['seed'] in (3201,3202)};assert len(a)==44
 ratios={r:[] for r in ('checkpoint','selective')};tr={r:[] for r in ratios}
 for k in sorted({x[0] for x in a}):
  B=int(k.split('b')[1])
  for seed in (3201,3202):
   for m,ref,route in [('m4s','m4','selective'),('checkpoint',f'm{B}','checkpoint')]:
    x,y=a[k,seed,m],a[k,seed,ref];delta=max(y['saved_bytes'])-max(x['saved_bytes']);assert delta>0
    ratios[route].append((peak(y)-peak(x))/delta);tr[route].append(secs(x)/secs(y))
 return {'mem':{k:st.median(v) for k,v in ratios.items()},'time':{k:st.median(v) for k,v in tr.items()},'samples':ratios,'time_samples':tr}
def forecasts(d,B,t,steps,anchors,modes,coef):
 s1=saved(d,B,t,steps,1,'eager');sf=saved(d,B,t,steps,B,'eager');p1,pf=anchors['m1']['peak'],anchors['full']['peak'];v1,vf=anchors['m1']['time'],anchors['full']['time'];slope=(pf-p1)/(sf-s1)
 out={}
 for m in modes:
  mb,route=cfg(B,m);s=saved(d,B,t,steps,mb,route);se=saved(d,B,t,steps,mb,'eager');p=p1+slope*(se-s1);v=vf+(v1-vf)*(math.ceil(B/mb)-1)/(B-1)
  if route!='eager':p-=coef['mem'][route]*(se-s);v*=coef['time'][route]
  out[m]=dict(saved=s,peak=p,time=v,naive=p1+s-s1,no_route=p1+slope*(s-s1))
 return out

def choose(pred,cap,kind='peak'):
 f=[m for m,r in pred.items() if r[kind]+GUARD<=cap]
 return min(f,key=lambda m:(pred[m]['time'],m)) if f else None

def freeze():
 co=coefficients();plans=[];start=time.perf_counter_ns()
 for k,(d,B,t) in WORK.items():
  anchors={m:dict(peak=peak(read(k,DEV,m)),time=secs(read(k,DEV,m))) for m in ('m1','full')};p=forecasts(d,B,t,STEPS,anchors,MODES,co)
  for f in CAPS:
   cap=int(anchors['full']['peak']*f);plans.append(dict(workload=k,fraction=f,cap=cap,selected=choose(p,cap),naive=choose(p,cap,'naive'),no_route=choose(p,cap,'no_route'),fixed='m4',forecasts=p,anchors=anchors))
 (R/'frozen.json').write_text(json.dumps(dict(coefficients=co,plans=plans,ns=time.perf_counter_ns()-start),separators=(',',':'))+'\n')
 print([(p['workload'],p['fraction'],p['selected']) for p in plans])
def exhaustive():
 f=json.loads((R/'frozen.json').read_text());plans=[];start=time.perf_counter_ns()
 for p in f['plans']:
  k=p['workload'];ref=read(k,DEV,'full');a={m:read(k,DEV,m) for m in MODES};feasible=[m for m,r in a.items() if peak(r)+GUARD<=p['cap'] and abs(r['nll']-ref['nll'])<=.005]
  plans.append(dict(workload=k,fraction=p['fraction'],cap=p['cap'],selected=min(feasible,key=lambda m:(secs(a[m]),m)) if feasible else None,feasible=feasible))
 (R/'exhaustive.json').write_text(json.dumps(dict(plans=plans,ns=time.perf_counter_ns()-start),separators=(',',':'))+'\n');print(plans)
if __name__=='__main__':
 {'freeze':freeze,'exhaustive':exhaustive}[sys.argv[1]]()
