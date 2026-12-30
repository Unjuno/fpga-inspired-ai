"""Split by source stage and cache per-example metrics for a 17-way mix grid."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage560'))
from count560 import fit, predict, data
from lut556 import train, T

SEEDS = range(201,207)
DOMAINS = (352,329,364)


def split():
    with np.load(ROOT.parent/'stage352'/'tokens.npz') as a:
        for cal in (False,True):
            arrays = [a[k] for k in a.files if (int(k.split('_')[0])>=343)==cal]
            x = T.from_numpy(np.concatenate(arrays).astype('int64'))
            yield x.unfold(1,5,1).reshape(-1,5).contiguous()


def extract(net,counts,rows):
    features,losses,hits = [],[],[]
    with T.no_grad():
        for b in rows.split(256):
            q = net(b[:,:4]).double().softmax(-1).numpy()
            p = np.stack([v for _,v,_ in predict(counts,b)])
            y = b[:,4].numpy()
            # No successor or overlap label enters the gate.
            for row,u,v in zip(b.tolist(),p,q,strict=True):
                ctx = counts.get(tuple(row[:4]),{})
                features.append((sum(ctx.values()),len(ctx),u.max(),v.max(),
                                 int(u.argmax()==v.argmax()),int(u.argmax()==row[3])))
            idx = np.arange(len(b))
            loss,hit = [],[]
            for a in range(17):
                prob = (p*a+q*(16-a))/16
                hit.append(prob.argmax(1)==y)
                loss.append(-np.log(prob[idx,y]))
            losses.append(np.stack(loss,1))
            hits.append(np.stack(hit,1))
    return dict(x=np.asarray(features),loss=np.concatenate(losses),hit=np.concatenate(hits))


def run(job):
    folder,seed = job
    base,cal = split()
    counts = fit(base)
    net = train((seed,'0123','flat','soft'),trainset=base)
    for d in DOMAINS:
        arrays = extract(net,counts,cal if d==352 else data(d))
        np.savez(folder/f'{seed}_{d}.npz',**arrays)
    return seed,len(base),len(cal)


if __name__=='__main__':
    folder = Path(sys.argv[1])
    folder.mkdir(exist_ok=True,parents=True)
    with ProcessPoolExecutor(3) as pool:
        for result in pool.map(run,((folder,s) for s in SEEDS)):
            print(*result,flush=True)
