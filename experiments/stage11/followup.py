import run as r,base as b,sliced as s,numpy as np,torch,time,json
from pathlib import Path
R=Path(__file__).parent
@torch.no_grad()
def hidden(m,t):
 x=m.emb(t)+m.pos(torch.arange(t.shape[1]));
 for bl in m.blocks:x,_=bl(x)
 return m.norm(x)[:,-1,:].numpy()
def main():
 data,info=b.corpus();old=json.loads((R/'prior_manifest.json').read_text());assert all(info[k]['sha256']==old['splits'][k]['sha256'] for k in info);out=[];roll=[]
 for kind in ['char128','lexical2048']:
  if kind=='lexical2048':data,_=r.tokenize(data);b.V=2048
  for seed in ([801,802,803] if kind=='char128' else [1101,1102,1103]):
   m=b.LM();state=torch.load((R/'prior'/f'trained_dense_{seed}.pt') if kind=='char128' else R/f'lexical_{seed}.pt',weights_only=True,map_location='cpu');m.load_state_dict(state['state_dict'] if kind=='char128' else state);m.eval()
   tr,_,_,w=r.features(m,data['train'],seed+22000,4);idx=np.argsort(-((tr**2).mean(0)*(w**2).mean(0)));va,_,_,_=r.features(m,data['val'],seed+31900,2);te,_,_,_=r.features(m,data['test'],seed+41900,4 if kind=='char128' else 2)
   vq,wq,_,_=r.quant(va,w,8);tq,_,_,_=r.quant(te,w,8);wq=np.ascontiguousarray(wq[:,idx]);vq=np.ascontiguousarray(vq[:,idx]);tq=np.ascontiguousarray(tq[:,idx]);z=tq.astype(np.int32)@wq.astype(np.int32).T
   for k in [1,5]:
    opts=[]
    for p in [8,16,24,32,40]:
     _,st=s.sliced(vq,wq,p,k);opts.append((st[:,0].mean(),p))
    cost,p=min(opts);o,st=s.sliced(tq,wq,p,k);assert np.array_equal(o,r.order(z,k));out.append(dict(kind=kind,seed=seed,k=k,prefix=p,val_ratio=cost/(len(w)*48),test_ratio=st[:,0].mean()/(len(w)*48),tokens=len(tq),match=1.))
   # Separate test prompts, same quantized output head for both rollout paths. No probability sampling.
   rng=np.random.default_rng(seed+61000);starts=rng.integers(0,len(data['test'])-16,8);prompt=torch.stack([data['test'][int(i):int(i)+16] for i in starts]);a=prompt.clone();c=prompt.clone();fp=prompt.clone();check=0
   for _ in range(16):
    xa,xc,xf=hidden(m,a),hidden(m,c),hidden(m,fp);aq,ww,_,_=r.quant(xa,w,8);cq,_,_,_=r.quant(xc,w,8);p=r.order(aq.astype(np.int32)@ww.astype(np.int32).T,1);q,_=r.head(cq,r.prep(ww),8,1,1);assert np.array_equal(p,q);check+=len(p);a=torch.cat([a,torch.from_numpy(p).long()],dim=1);c=torch.cat([c,torch.from_numpy(q).long()],dim=1);fp=torch.cat([fp,torch.from_numpy((xf@w.T).argmax(1)[:,None]).long()],dim=1)
   roll.append(dict(kind=kind,seed=seed,prompts=8,steps=16,decisions=check,quantized_equal=int(torch.equal(a,c)),fp32_complete_sequences_equal=int((a==fp).all(1).sum()),fp32_generated_token_agreement=float((a[:,16:]==fp[:,16:]).float().mean())))
   print(kind,seed,flush=True)
 r.write('validation_selected.csv',out);r.write('rollouts.csv',roll)
if __name__=='__main__':main()
