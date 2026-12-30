"""Single-thread CPU timing of batch-one verified dense rollout paths."""
from pathlib import Path
import csv
import sys
from time import perf_counter_ns
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage340'))
from decode340 import T,setup,corpus,backbone,head,MODES,cluster


@T.inference_mode()
def rollout(model,params,batch,mode,path):
    caches = model.caches(1,96) if path!='full' else None
    cache = cluster.Cluster('270',1) if path=='verify' else None
    seq = batch[:,:64]
    predictions = []
    feature = scoring = audit = 0
    start = perf_counter_ns()
    for t in range(32):
        a = perf_counter_ns()
        hidden = backbone(model,seq,caches)
        b = perf_counter_ns()
        v,keys,top,win = head(hidden,params,mode,seq)
        c = perf_counter_ns()
        if cache is not None:
            cache.step(v,keys,top,t==0,seq,hidden)
        d = perf_counter_ns()
        predictions.append(win)
        seq = T.cat((seq,(batch[:,64+t] if mode=='reference' else win)[:,None]),1)
        feature += b-a
        scoring += c-b
        audit += d-c
    elapsed = perf_counter_ns()-start
    return T.cat(predictions),[elapsed,feature,scoring,audit if cache is not None else 0]


def main():
    assert T.get_num_threads()==1
    model,params = setup(116)
    names,rows = corpus(ROOT.parent/'stage329')
    paths = ('full','kv','verify')
    for p in paths:
        rollout(model,params,rows[:1],'full3',p)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','input','window','rep','path','elapsed_ns','feature_ns','head_ns','audit_ns','flips'])
        for rep in range(3):
            for i in range(0,len(rows),8):
                for mode in MODES:
                    results = {}
                    for p in paths[rep:]+paths[:rep]:
                        results[p] = rollout(model,params,rows[i:i+1],mode,p)
                    assert T.equal(results['kv'][0],results['verify'][0])
                    for p,(pred,timing) in results.items():
                        out.writerow([mode,*names[i],rep,p,*timing,int((pred!=results['full'][0]).sum())])


if __name__=='__main__':
    main()
