from run import *
from torch.profiler import profile,ProfilerActivity
@torch.no_grad()
def main():
 m=LM();m.load_state_dict(torch.load(R/'dense_1801.pt',weights_only=True));data,_,_=corpus();cal=calibrate(m,batches(data['train'],18200,8));z=combine(m,{i:map_att(b.att,cal[i],12,'pca')[0] for i,b in enumerate(m.blocks)});rows=[];x=torch.randint(V,(4,1025),generator=torch.Generator().manual_seed(123))
 for name,model in [('dense',m),('pca12',z)]:
  for route in ['native','group']:
   p=packed(model,route);c=p.caches(4,1025);p(x[:,:1024],c,last=True);p(x[:,1024:],c,1024,last=True)
   with profile(activities=[ProfilerActivity.CPU],profile_memory=True) as prof:p(x[:,1024:],c,1024,last=True)
   for e in prof.key_averages():
    if any(k in e.key for k in ['scaled_dot','repeat_interleave','bmm','matmul','softmax','clone','copy_']):rows.append(dict(model=name,route=route,op=e.key,count=e.count,self_cpu_time_us=e.self_cpu_time_total,self_cpu_memory_bytes=e.self_cpu_memory_usage,cpu_memory_bytes=e.cpu_memory_usage))
 write_csv('route_profile.csv',rows)
 for r in rows:print(r)
if __name__=='__main__':main()
