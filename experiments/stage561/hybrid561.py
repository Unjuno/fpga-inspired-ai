"""Measure the learned predictor as a fallback to exact context counts."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage560'))
from count560 import data, fit, predict
from lut556 import T, train


def evaluate(job):
    seed,kind,mode = job
    net = train((seed,'0123',kind,mode))
    counts = fit(data(352))
    result = []
    with T.no_grad():
        for domain in (329,364):
            rows = data(domain)
            groups = {}
            for b in rows.split(512):
                logits = net(b[:,:4])
                probs = logits.double().softmax(-1).numpy()
                for (label,p,y),q in zip(predict(counts,b),probs,strict=True):
                    # The fixed mixture has no access to the target.
                    for path,r in (('net',q),('mean',(p+q)*.5)):
                        for k in ('all',label):
                            groups.setdefault((path,k),[]).append((-np.log(r[y]),int(r.argmax()==y)))
            for (path,k),values in groups.items():
                result.append((*job,domain,path,k,len(values),*np.mean(values,axis=0)))
    return result


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f, ProcessPoolExecutor(2) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed gate mode domain path group n nll acc'.split())
        jobs = ((s,g,m) for s in range(201,207) for g,m in (('bound','hard'),('flat','soft')))
        for rows in pool.map(evaluate,jobs):
            out.writerows(rows)
            f.flush()
