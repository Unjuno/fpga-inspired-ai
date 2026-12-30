"""Bound the score error caused by dropping small quantized activations."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage441'))
from bench441 import T,Decoder,corpus,pack,build,capture,project


def certify(dec,x,w,v,exact,threshold):
    # A dropped product's maximum contribution is independent of code.
    # Rounding the two accumulators can expand the upper endpoint to ceil.
    dropped=(x*(x.abs()<=threshold)).long()
    high=T.maximum(dropped*w.max(1).values,dropped*w.min(1).values)
    low=T.minimum(dropped*w.max(1).values,dropped*w.min(1).values)
    scale=dec.data[4].view(1,24)
    upper=((high.view(-1,24,4).sum(2)*scale+511)//512).sum(1)
    lower=((low.view(-1,24,4).sum(2)*scale)//512).sum(1)
    index=dec.data[-1].long()+T.arange(24)*16
    scores=T.zeros(len(x),2048,dtype=T.long)
    for g in range(24):
        scores+=v[:,index[:,g]]
    keys=scores*2048-T.arange(2048)
    top=keys.topk(2,dim=1).values
    winner=(-top[:,0])%2048
    delta=(exact-v).gather(1,index[winner]).sum(1)
    assert T.all((lower<=delta)&(delta<=upper))
    margin=top[:,0]-top[:,1]
    return winner,margin>(upper-lower)*2048,margin>(upper-delta)*2048


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('seed block mode bound positions skipped_vectors flips certified false_accept'.split())
        for seed in (116,117,118):
            dec=Decoder(api,seed)
            w,masks=pack(dec)
            for block in range(4):
                y=capture(dec,rows,block)
                x,exact,ids,_=project(dec,'base',y,w,masks)
                for mode,threshold in [('x1',1),('x4',4)]:
                    _,v,out,_=project(dec,mode,y,w,masks)
                    winner,basic,tight=certify(dec,x,w,v,exact,threshold)
                    assert T.equal(winner,out) and not (basic&~tight).any()
                    for method,ok in [('range',basic),('winner',tight)]:
                        wr.writerow([seed,block,mode,method,len(x),int((x.abs()<=threshold).sum()),
                                     int((out!=ids).sum()),int(ok.sum()),int((ok&(out!=ids)).sum())])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
