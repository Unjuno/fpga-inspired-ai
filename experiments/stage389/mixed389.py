"""Native mixed-cap decode with and without a redundant allocation guard."""
from pathlib import Path
import sys
import csv
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage386'))
sys.path.insert(0,str(ROOT.parent/'stage388'))
from scratch386 import T,Decoder,compile_pages,corpus,prepare,scratch,run
from direct384 import serve,replay
from bounds388 import profiles,bound


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('seed block profile stop rep policy budget steps ticks blocked peak flips ns'.split())
        for seed in (116,118):
            decoder=Decoder(api,seed)
            for block in range(2):
                batch=rows[64*block:64*block+64]
                pre,y=scratch(decoder,batch)
                kv,hidden=prepare(decoder,batch)
                for profile,limits in profiles(block):
                    caps=T.tensor(limits,dtype=T.int32)
                    size=bound(limits)
                    policies=[('max',256,7),('fixed',128,7),('guard',size,7),('top',size,8)]
                    for stop in (-1,32):
                        _,base,ref,lens,_=serve(decoder,kv,hidden,caps,8,'refill',stop)
                        expected={b:replay(lens.tolist(),8,b,'grow')[:3] for b in (128,256,size)}
                        for rep in range(-1,4):
                            for policy,b,v in policies[rep:]+policies[:rep]:
                                pool=T.full((12,b,24),float('nan'))
                                ns,stats,out,_=run(decoder,(None,pre,pool),y,caps,stop,8,b,v,False)
                                assert tuple(stats[:3])==expected[b]
                                if policy!='fixed':
                                    assert stats[0]==base and stats[1]==0
                                if rep>=0:
                                    w.writerow([seed,block,profile,stop,rep,policy,b,int(lens.sum())-64,
                                                *stats[:3],int((out!=ref).sum()),ns])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_pages(tmp))
