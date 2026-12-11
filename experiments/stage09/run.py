import base as b
import ast,copy,csv,hashlib,importlib.util,json,math,pathlib,random,sys,time
import numpy as np,torch
from torch import nn
from torch.nn import functional as F
R=pathlib.Path(__file__).parent
SEEDS=[801,802,803]; STEPS=160; INTERVAL=20; LR=.001
MODES=['frozen','full','blocks_all','lora4','fixed0','fixed1','fixed2','fixed_probe','cycle','dynamic','guard','full_replay']
# Predeclared: dynamic vs full, target NLL gap <= .10, time <= .80, old NLL increase <= full.
# dynamic vs fixed_probe and cycle: target NLL <= comparator+.02.
def digest(s):return hashlib.sha256(s.encode()).hexdigest()
def new_corpus(package,kind):
 root=pathlib.Path(importlib.util.find_spec(package).submodule_search_locations[0]);groups={};manifest=[]
 class Strip(ast.NodeTransformer):
  def clean(self,n):
   self.generic_visit(n)
   if n.body and isinstance(n.body[0],ast.Expr) and isinstance(n.body[0].value,ast.Constant) and isinstance(n.body[0].value.value,str):n.body=n.body[1:] or [ast.Pass()]
   return n
  visit_Module=visit_ClassDef=visit_FunctionDef=visit_AsyncFunctionDef=clean
 for p in sorted(root.rglob('*.py')):
  rel=p.relative_to(root);parts=rel.parts
  if len(parts)>5 or any(x in ('tests','test','__pycache__','testing','benchmarks','externals') for x in parts) or p.name.startswith('test_'):continue
  try:tr=ast.parse(p.read_text(encoding='utf8'))
  except (OSError,SyntaxError,UnicodeError):continue
  if kind=='docs':
   ss=[]
   for n in ast.walk(tr):
    if isinstance(n,(ast.Module,ast.ClassDef,ast.FunctionDef,ast.AsyncFunctionDef)):
     s=ast.get_docstring(n,clean=True)
     if s and len(s)>=60:ss.append(s)
   text='\n\n'.join(ss)
  else:text=ast.unparse(Strip().visit(tr))
  text=text.encode('ascii','replace').decode()+'\n\n'
  if len(text)<100:continue
  group=parts[0] if len(parts)>1 else p.stem;groups.setdefault(group,[]).append(text);manifest.append({'file':str(rel),'group':group,'chars':len(text),'sha256':digest(text)})
 keys=sorted(groups,key=lambda g:digest(package+':'+g));n=len(keys);nva=max(2,round(n*.15));nte=max(2,round(n*.2));spl={'train':keys[nva+nte:],'val':keys[:nva],'test':keys[nva:nva+nte]}
 data={};info={}
 for k,gs in spl.items():
  text=''.join(''.join(groups[g]) for g in sorted(gs));assert len(text)>10000,(k,len(text),gs)
  data[k]=torch.tensor(list(text.encode('ascii')),dtype=torch.long);info[k]={'chars':len(text),'groups':sorted(gs),'sha256':digest(text)}
 return data,dict(package=package,kind=kind,splits=info,files=manifest)
class LoRA(nn.Module):
 def __init__(self,layer,r):
  super().__init__();self.base=layer;self.a=nn.Parameter(torch.empty(r,layer.in_features));self.b=nn.Parameter(torch.zeros(layer.out_features,r));nn.init.kaiming_uniform_(self.a,a=math.sqrt(5))
 def forward(self,x):return self.base(x)+F.linear(F.linear(x,self.a),self.b)
def loss(m,xy):x,y=xy;return F.cross_entropy(m(x).reshape(-1,b.V),y.flatten())
def clear(m):
 for p in m.parameters():p.grad=None
def set_active(m,indices):
 m.requires_grad_(False)
 for i in indices:m.blocks[i].requires_grad_(True)
def active(m):return [p for p in m.parameters() if p.requires_grad]
def opt_bytes(opt):return sum(v.numel()*v.element_size() for s in opt.state.values() for v in s.values() if torch.is_tensor(v))
def gs(m):return sum(p.grad.numel() for p in m.parameters() if p.grad is not None)
def make_opt(m):return torch.optim.AdamW(active(m),lr=LR,weight_decay=.01)
def eval_pair(m,val,test,oval,otest):return {k+'_nll':b.evaluate(m,bs)[0] for k,bs in [('val',val),('test',test),('old_val',oval),('old_test',otest)]}
def train_one(base,mode,train,oldtrain,seed,domain):
 m=copy.deepcopy(base);torch.manual_seed(seed+314);m.train();clear(m);opt=None;chosen=None;switches=0;history=[];trace=[];gp=0;maxgp=0;maxop=0;actsum=0;probes=0;replay=0;calls=0
 if mode=='frozen':return m,dict(sec=0.,active_params_mean=0,grad_params_mean=0,grad_params_peak=0,optimizer_bytes_peak=0,updates=0,probes=0,old_batches=0,switches=0,history='',train_tokens=0,grad_calls=0),trace
 t0=time.perf_counter()
 if mode in ('full','full_replay'):m.requires_grad_(True);opt=make_opt(m)
 elif mode=='blocks_all':set_active(m,range(b.N));opt=make_opt(m)
 elif mode=='lora4':
  m.requires_grad_(False)
  for bl in m.blocks:
   for mod,name in [(bl,'qkv'),(bl,'proj'),(bl.ff,'up'),(bl.ff,'down')]:setattr(mod,name,LoRA(getattr(mod,name),4))
  opt=make_opt(m)
 elif mode in ['fixed0','fixed1','fixed2','cycle']:
  chosen=0 if mode=='cycle' else int(mode[-1]);set_active(m,[chosen]);opt=make_opt(m)
 for step,xy in enumerate(train):
  clear(m);probe=(mode in ('dynamic','guard') and step%INTERVAL==0) or (mode=='fixed_probe' and step==0)
  if probe:
   set_active(m,range(b.N));loss(m,xy).backward();calls+=1;probes+=1;current=gs(m);gp+=current;maxgp=max(maxgp,current)
   saved=[[p.grad.detach().clone() for p in bl.parameters()] for bl in m.blocks];scores=[sum(float(g.square().sum()) for g in gvec) for gvec in saved];align=[0.]*b.N
   if mode=='guard':
    clear(m);loss(m,oldtrain[step]).backward();calls+=1;replay+=1;current=gs(m);gp+=current;maxgp=max(maxgp,current)
    align=[sum(float((p.grad*g).sum()) for p,g in zip(bl.parameters(),gvec)) for bl,gvec in zip(m.blocks,saved)]
   utility=[max(0.,s-2*max(0.,-a))/(b.N-i+1) for i,(s,a) in enumerate(zip(scores,align))]
   new=int(np.argmax(utility));clear(m);set_active(m,[new])
   for p,g in zip(m.blocks[new].parameters(),saved[new]):p.grad=g
   if chosen!=new:
    switches+=int(chosen is not None);chosen=new;opt=make_opt(m)
   history.append(str(chosen));trace.append(dict(seed=seed,domain=domain,mode=mode,step=step,chosen=chosen,**{f'g{i}':v for i,v in enumerate(scores)},**{f'align{i}':v for i,v in enumerate(align)},**{f'utility{i}':v for i,v in enumerate(utility)}));del saved
  else:
   if mode=='cycle' and step%INTERVAL==0:
    new=(step//INTERVAL)%b.N
    if chosen!=new:switches+=1;chosen=new;set_active(m,[new]);opt=make_opt(m)
    history.append(str(chosen))
   if mode=='full_replay' and step%5==0:l=.8*loss(m,xy)+.2*loss(m,oldtrain[step]);replay+=1
   else:l=loss(m,xy)
   l.backward();calls+=1;current=gs(m);gp+=current;maxgp=max(maxgp,current)
  ps=active(m);assert all(p.grad is not None for p in ps);assert all(p.grad is None for p in m.parameters() if not p.requires_grad)
  actsum+=sum(p.numel() for p in ps);torch.nn.utils.clip_grad_norm_(ps,1.);opt.step();maxop=max(maxop,opt_bytes(opt))
 elapsed=time.perf_counter()-t0
 before=base.state_dict();after=m.state_dict()
 if mode=='lora4':
  for k,v in before.items():
   ak=k if k in after else k.rsplit('.',1)[0]+'.base.'+k.rsplit('.',1)[1];assert torch.equal(v,after[ak]),k
 if mode.startswith('fixed'):
  for k,v in before.items():
   if not k.startswith(f'blocks.{chosen}.'):assert torch.equal(v,after[k]),k
 if mode in ('dynamic','guard','cycle','blocks_all'):
  for k,v in before.items():
   if not k.startswith('blocks.'):assert torch.equal(v,after[k]),k
 clear(m)
 return m,dict(sec=elapsed,active_params_mean=actsum/STEPS,grad_params_mean=gp/STEPS,grad_params_peak=maxgp,optimizer_bytes_peak=maxop,updates=STEPS,probes=probes,old_batches=replay,switches=switches,history=''.join(history),train_tokens=(STEPS+replay)*b.B*b.T,grad_calls=calls),trace
def save(file,rows):
 with (R/file).open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def main():
 t0=time.perf_counter();old,oi=b.corpus();new={};infos={}
 for key,pkg,kind in [('numpy_docs','numpy','docs'),('sklearn_code','sklearn','code')]:
  new[key],infos[key]=new_corpus(pkg,kind);print(key,[(k,v['chars'],len(v['groups'])) for k,v in infos[key]['splits'].items()],flush=True)
 (R/'target_manifest.json').write_text(json.dumps(infos,indent=2));rows=[];traces=[]
 for seed in SEEDS:
  base=b.LM();base.load_state_dict(torch.load(R/f'dense_{seed}.pt',map_location='cpu',weights_only=True)['state_dict']);base.eval()
  oval=b.batches(old['val'],seed+900,24);otest=b.batches(old['test'],seed+901,48)
  for di,(domain,data) in enumerate(new.items()):
   train=b.batches(data['train'],seed+1000+di*100,STEPS);oldtrain=b.batches(old['train'],seed+2000,STEPS);val=b.batches(data['val'],seed+3000+di*100,24);test=b.batches(data['test'],seed+4000+di*100,48);bm=eval_pair(base,val,test,oval,otest)
   modes=list(MODES);random.Random(seed+di).shuffle(modes)
   for mode in modes:
    m,stat,trace=train_one(base,mode,train,oldtrain,seed,domain);met=eval_pair(m,val,test,oval,otest);r=dict(seed=seed,domain=domain,mode=mode,**stat,**met,delta_old_nll=met['old_test_nll']-bm['old_test_nll'],delta_target_nll=met['test_nll']-bm['test_nll'],target_ppl=math.exp(met['test_nll']),old_ppl=math.exp(met['old_test_nll']),total_params=sum(p.numel() for p in m.parameters()));rows.append(r);traces+=trace
    print(seed,domain,mode,'new',round(r['test_nll'],3),'old+',round(r['delta_old_nll'],3),'sec',round(r['sec'],3),'hist',r['history'],flush=True)
    if mode in ('dynamic','guard','full','lora4','fixed_probe'):torch.save(m.state_dict(),R/f'{domain}_{seed}_{mode}.pt')
   save('raw.csv',rows);save('routing.csv',traces)
 env=dict(seconds=time.perf_counter()-t0,seeds=SEEDS,steps=STEPS,interval=INTERVAL,lr=LR,torch=torch.__version__,numpy=np.__version__,python=sys.version,cpu=next(s.split(':',1)[1].strip() for s in pathlib.Path('/proc/cpuinfo').read_text().splitlines() if s.startswith('model name')),threads=torch.get_num_threads(),threadpools=b.threadpool_info(),old=oi)
 (R/'environment.json').write_text(json.dumps(env,indent=2));print('DONE',env['seconds'],flush=True)
if __name__=='__main__':main()
