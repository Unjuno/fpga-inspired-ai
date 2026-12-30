"""Decide whether to invoke the exception path using only base-side features."""
import sys
import csv
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage196'))
from gates import T,features,targets,read,restore,banks,datasets,outputs,metrics


def signals(x,w,theta):
    peaks = T.cat([(batch@w.T).topk(2).values for batch in x.split(512)])
    return {'margin':peaks[:,1]-peaks[:,0],'peak':-peaks[:,0],'ridge':x@theta}


def main():
    h,y,test = features()
    ids,mask = targets(y)
    data = list(datasets(test))
    hx = h.double()-h.double().mean(0)
    target = mask[y].double()
    theta = T.linalg.solve(hx.T@hx+T.eye(96)*10,hx.T@(target-target.mean())).float()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed method dataset gate percent cutoff calls tokens baseline taken hits lost correct'.split())
        for seed in (116,117,118):
            w = restore(*read(seed,128,4,188))
            calibration = signals(h,w,theta)
            models = list(banks(seed,h))
            for label,x,t in data:
                values = signals(x,w,theta)
                for method,a,b in models:
                    base,alt,gap = outputs(x,w,ids,a,b)
                    for gate,v in values.items():
                        for rate in (5,10,25,50,100):
                            cutoff = float(T.quantile(calibration[gate],1-rate/100)) if rate<100 else -1e9
                            call = v>=cutoff
                            take = call & (gap>0)
                            out.writerow([seed,method,label,gate,rate,cutoff,int(call.sum()),*metrics(base,alt,t,take)])
                f.flush()


if __name__=='__main__':
    main()
