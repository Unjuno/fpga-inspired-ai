"""Paired full-prefix and cached Transformer A traces with the integer head."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage306'))
from search306 import cluster,T,cuts,corpus,MODES
from anchors import trial,read,packed,unique,inputs,score,mask

cluster.MAPS = {'270':(T.arange(32),cuts(2745410467))}
HEADER = 'seed,mode,input,window,path,step,winner,target,candidates,checks,skip,cost\n'


def setup(seed):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    return model,(q,s,codes,inv,index)


def backbone(model,seq,caches):
    offset = seq.size(1)-1 if caches is not None and seq.size(1)>64 else 0
    h = model.emb(seq[:,offset:])
    for i,block in enumerate(model.blocks):
        h = block(h,None if caches is None else caches[i],offset)
    return model.norm(h[:,-1])


def head(hidden,params,mode,seq):
    q,s,codes,inv,index = params
    v = inputs(hidden,q,s)[2]
    z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
    keys = z.long()*2048-T.arange(2048)
    top = keys.topk(33).values
    if mode=='full3':
        mask(mode,seq[:,64:],keys)
    return v.transpose(0,1),keys,top,(-keys.amax(1))%2048


@T.inference_mode()
def trace(seed):
    model,params = setup(seed)
    names,rows = corpus(ROOT.parent/'stage329')
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for start in range(0,len(rows),64):
            batch = rows[start:start+64]
            for mode in MODES:
                for path in ('full','kv'):
                    seq = batch[:,:64]
                    cache = cluster.Cluster('270',len(seq))
                    caches = model.caches(len(seq),96) if path=='kv' else None
                    for step in range(32):
                        hidden = backbone(model,seq,caches)
                        v,keys,top,win = head(hidden,params,mode,seq)
                        before = cache.stats.clone()
                        cache.step(v,keys,top,step==0,seq,hidden)
                        target = batch[:,64+step]
                        for i,(_,n,k,skip,_,_) in enumerate((cache.stats-before).tolist()):
                            out.writerow([seed,mode,*names[start+i],path,step,int(win[i]),int(target[i]),
                                          n,k,skip,2944*(1-skip)+8*n+5*k])
                        seq = T.cat((seq,(target if mode=='reference' else win)[:,None]),1)


if __name__=='__main__':
    if len(sys.argv)>1:
        trace(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==123*3*2*32 for p in parts)
        (ROOT/'raw.csv').write_text(HEADER+''.join(parts))
