"""Batch-one integer decoding that can actually bypass the full score kernel."""
from pathlib import Path
import csv
import sys
from time import perf_counter_ns
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage340'))
from decode340 import T,setup,corpus,backbone,inputs,score,MODES,cluster
from anchors import PLAN
from constrained import blocked


def decode(model,params,batch,mode,path):
    q,s,codes,inv,index = params
    caches = model.caches(1,96)
    seq = batch[:,:64]
    tokens = T.arange(2048)
    channels = T.arange(0,96,3)
    cut = cluster.MAPS['270'][1]
    fifo = []
    wins,skips = [],[]
    head_ns = 0
    start = perf_counter_ns()
    for t in range(32):
        hidden = backbone(model,seq,caches)
        a = perf_counter_ns()
        v = inputs(hidden,q,s)[2]
        ban = blocked(wins,3,32) if mode=='full3' else set()
        winner = None
        if path!='dense':
            tag = (cluster.quantize(hidden)[0,channels]>=cut).int()
            if fifo:
                old = min(fifo,key=lambda entry:int((tag!=entry[0]).sum()))
                _,prior,ids,limits = old
                delta = int((v-prior).amax(-1).sum())
                keys = score(v,index[:,ids])[0].long()*2048-ids
                for token in ban:
                    keys[ids==token] = -(1<<50)
                if path=='final':
                    best = int(keys.max())
                    if best//2048>limits[-1]+delta:
                        winner = -best%2048
                else:
                    best = keys.cummax(0).values.tolist()
                    for rank,limit in zip(PLAN,limits):
                        if best[rank-1]//2048>limit+delta:
                            winner = -best[rank-1]%2048
                            break
        skips.append(int(winner is not None))
        if winner is None:
            z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
            keys = z[0].long()*2048-tokens
            if path!='dense':
                top = keys.topk(33).values
                limits = (top[PLAN]//2048).tolist()
                limits[:3] = [x|255 for x in limits[:3]]
                fifo = [(tag,v,(-top[:32])%2048,limits)]+fifo[:3]
            if ban:
                keys[list(ban)] = -(1<<50)
            winner = int(keys.argmax())
        head_ns += perf_counter_ns()-a
        wins.append(winner)
        feed = batch[:,64+t:65+t] if mode=='reference' else T.tensor([[winner]])
        seq = T.cat((seq,feed),1)
    return perf_counter_ns()-start,head_ns,wins,skips


@T.inference_mode()
def main():
    assert T.get_num_threads()==1
    model,params = setup(116)
    names,rows = corpus(ROOT.parent/'stage329')
    paths = ('dense','final','prefix')
    for p in paths:
        decode(model,params,rows[:1],'full3',p)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','input','window','rep','path','elapsed_ns','head_ns','scans','skips','mismatches'])
        for rep in range(3):
            for i in range(0,len(rows),8):
                for mode in MODES:
                    runs = {p:decode(model,params,rows[i:i+1],mode,p) for p in paths[rep:]+paths[:rep]}
                    assert runs['final'][3]==runs['prefix'][3]
                    for p,(elapsed,head,wins,skips) in runs.items():
                        errors = sum(a!=b for a,b in zip(wins,runs['dense'][2]))
                        assert errors==0
                        out.writerow([mode,*names[i],rep,p,elapsed,head,32-sum(skips),sum(skips),errors])


if __name__=='__main__':
    main()
