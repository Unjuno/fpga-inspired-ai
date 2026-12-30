"""End-to-end four-token prediction from input IDs to a dense probability tensor."""
from pathlib import Path
from time import perf_counter_ns as clock
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage567'))
from skip567 import T, split, fit, data, train, run, select
from lut556 import V


def policy(stage,policy):
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as f:
        tables = {r['table'] for r in csv.DictReader(f) if r['seed']=='201'
                  and r['address']=='count' and r['policy']==policy}
    table, = tables
    return stage,policy,np.array(table.split(),dtype=int)


class Direct:
    def __init__(self,counts):
        self.counts = counts
        self.uni = np.full(V,.5)
        for y,n in counts[()].items():
            self.uni[y] += n
        self.uni /= self.uni.sum()

    def __call__(self,inputs,config):
        stage,key,table = config
        probs = np.empty((len(inputs),V))
        features = np.zeros((len(inputs),6))
        for j,row in enumerate(inputs.tolist()):
            p = probs[j]
            p[:] = self.uni
            for i in range(3,-1,-1):
                cnt = self.counts.get(tuple(row[i:]))
                if cnt:
                    p *= len(cnt)
                    for y,n in cnt.items():
                        p[y] += n
                    p /= sum(cnt.values())+len(cnt)
            features[j,0] = int(bool(cnt))
            features[j,2] = p.max()
            features[j,5] = p.argmax()==row[-1]
        w = select(features,stage,key,'count',table)
        return T.from_numpy(probs),T.from_numpy(w)


def execute(net,lookup,inputs,config,sparse,engine):
    start = clock()
    p,w = lookup(inputs,config)
    mid = clock()
    pred = engine(net,inputs,p,w,sparse)
    end = clock()
    return pred,w,mid-start,end-mid,end-start


@T.inference_mode()
def bench(net,lookup,rows,config,batch,engine,repeats):
    for sparse in (0,1):
        execute(net,lookup,rows[:batch,:4],config,sparse,engine)
    for i in range(repeats):
        times = np.zeros((2,3),dtype=np.int64)
        error = loss = flips = skip = 0
        for j,b in enumerate(rows.split(batch)):
            outputs = {}
            for sparse in ((0,1) if (i+j)%2==0 else (1,0)):
                pred,w,*elapsed = execute(net,lookup,b[:,:4],config,sparse,engine)
                times[sparse] += elapsed
                outputs[sparse] = pred
            a,z = outputs[0],outputs[1]
            error = max(error,float((a-z).abs().max()))
            flips += int((a.argmax(1)!=z.argmax(1)).sum())
            skip += int((w==16).sum())
            loss -= float(z[T.arange(len(b)),b[:,4]].log().sum())
        yield [i,skip,error,flips,loss/len(rows),*times.ravel()]


def main(root,backend,engine=run,batches=(256,),repeats=2):
    base,_ = split()
    net = train((201,'0123','flat','soft'),trainset=base)
    lookup = backend(fit(base))
    with (root/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(('stage policy domain batch n repeat skip error flips nll '
                      'lookup0 mix0 full lookup1 mix1 sparse').split())
        for d in (329,364):
            rows = data(d)
            for st,key in ((564,'2'),(565,'8')):
                for batch in batches:
                    for result in bench(net,lookup,rows,policy(st,key),batch,engine,repeats):
                        out.writerow([st,key,d,batch,len(rows),*result])
                        f.flush()


if __name__=='__main__':
    main(ROOT,Direct)
