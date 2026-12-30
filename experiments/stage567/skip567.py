"""Execute only selected network rows and compare to the full fixed-grid replay."""
from pathlib import Path
from time import perf_counter_ns
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage562'))
from cache562 import split, fit, predict, data, T, train
from gates562 import select


def run(net,inputs,p,w,sparse):
    if sparse:
        ids = (w!=16).nonzero().flatten()
        output = p.clone()
        if len(ids):
            q = net(inputs[ids]).double().softmax(-1)
            a = w[ids,None]
            output[ids] = (p[ids]*a+q*(16-a))/16
        return output
    q = net(inputs).double().softmax(-1)
    return (p*w[:,None]+q*(16-w[:,None]))/16


@T.inference_mode()
def benchmark(net,counts,rows,stage,r):
    table = np.array(r['table'].split(),dtype=int)
    batches = []
    for b in rows.split(256):
        p = np.stack([u for _,u,_ in predict(counts,b)])
        x = np.zeros((len(b),6))
        x[:,0] = [sum(counts.get(tuple(ctx),{}).values()) for ctx in b[:,:4].tolist()]
        x[:,2] = p.max(1)
        x[:,5] = p.argmax(1)==b[:,3].numpy()
        w = select(x,stage,r['policy'],'count',table)
        batches.append((b[:,:4],T.from_numpy(p),T.from_numpy(w),b[:,4]))
    times = np.zeros((4,2),dtype=np.int64)
    error = flips = skipped = loss = 0
    for j,(x,p,w,y) in enumerate(batches):
        ref = run(net,x,p,w,False)
        actual = run(net,x,p,w,True)
        error = max(error,float((ref-actual).abs().max()))
        flips += int((ref.argmax(1)!=actual.argmax(1)).sum())
        loss -= float(actual[T.arange(len(y)),y].log().sum())
        skipped += int((w==16).sum())
        for i in range(4):
            for sparse in ((0,1) if (i+j)%2==0 else (1,0)):
                start = perf_counter_ns()
                run(net,x,p,w,sparse)
                times[i,sparse] += perf_counter_ns()-start
    assert skipped==int(r['skip']) and abs(loss/len(rows)-float(r['nll']))<1e-5
    return [skipped,error,flips,loss/len(rows),*np.median(times,axis=0)]


if __name__=='__main__':
    base,_ = split()
    counts = fit(base)
    net = train((201,'0123','flat','soft'),trainset=base)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage policy domain n skip error flips nll dense_ns sparse_ns'.split())
        for stage,policies in ((564,('2',)),(565,('4','8','14'))):
            with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as src:
                for r in csv.DictReader(src):
                    if r['seed']=='201' and r['address']=='count' and r['policy'] in policies:
                        rows = data(int(r['domain']))
                        out.writerow([stage,r['policy'],r['domain'],len(rows),*benchmark(net,counts,rows,stage,r)])
                        f.flush()
