"""Known limits and token-triggered stops on the same greedy streams."""
from pathlib import Path
import csv
import random
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage370'))
from refill370 import T,Decoder,compile_refill,corpus,POLICIES,prepare,serve


@T.inference_mode()
def main(api,stage):
    assert T.get_num_threads()==1
    decoder=Decoder(api,116)
    _,rows=corpus(ROOT.parent/'stage352')
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('block profile width rep policy steps ticks ns flips finishes lengths'.split())
        for block in range(4):
            kv,y=prepare(decoder,rows[64*block:64*block+64])
            caps=T.full((64,),32,dtype=T.int32)
            ref=serve(decoder,kv,y,caps,4,'fixed')[2]
            rng=random.Random(371+block)
            profiles={'equal':[16]*64,'spread':[2+i%31 for i in range(64)],'split':[4,28]*32}
            if stage==372:
                profiles={10:[],32:[],46:[]}
            for name,values in profiles.items():
                rng.shuffle(values)
                stop=name if stage==372 else -1
                positions=T.arange(1,33,dtype=T.int32)
                lens=(T.where(ref==stop,positions,32).amin(1) if stage==372
                      else T.tensor(values,dtype=T.int32))
                expected=T.where(positions<=lens[:,None],ref,-1)
                for width in (4,8):
                    for rep in range(-1,4):
                        for p in POLICIES[rep:]+POLICIES[:rep]:
                            limits=caps if stage==372 and p in POLICIES[:2] else lens
                            ns,ticks,out,actual,end=serve(decoder,kv,y,limits,width,p,stop)
                            assert T.equal(actual,lens)
                            flips=int((out!=expected).sum())
                            if rep>=0:
                                w.writerow([block,name,width,rep,p,int(lens.sum())-64,ticks,ns,flips,
                                            *(' '.join(map(str,t.tolist())) for t in (end,lens))])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        api=compile_refill(tmp)
        for stage in (371,372):
            main(api,stage)
