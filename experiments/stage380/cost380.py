"""Compare unlimited refill with real, capacity-constrained lane rotation."""
import csv
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage378'))
from run378 import T,Decoder,corpus,compile_pages,prepare,serve,run,traces,replay


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    decoder=Decoder(api,116)
    _,rows=corpus(ROOT.parent/'stage352')
    policies=[(0,0),(4,128),(8,128),(16,128),(8,256)]
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('profile block rep page budget payload_bytes ticks flips ns'.split())
        for (_,profile,block),lens,base in traces():
            if profile not in ('spread','32','equal'):
                continue
            start=64*int(block)
            kv,y=prepare(decoder,rows[start:start+64])
            compact=kv[:64,:,:,:,:64,:].contiguous()
            pools={n:T.zeros(12,n,24) for n in (128,256)}
            stop=32 if profile=='32' else -1
            caps=T.tensor([32]*64 if stop>=0 else lens,dtype=T.int32)
            ref=serve(decoder,kv,y,caps,8,'refill',stop)[2]
            expected={(p,b):replay(lens,p,b,'grow')[0] if p else base for p,b in policies}
            for rep in range(-1,len(policies)):
                for page,budget in policies[rep:]+policies[:rep]:
                    if page:
                        ns,stats,out,_=run(decoder,(kv,compact,pools[budget]),y,caps,stop,
                                           page,budget,3,False)
                        ticks=stats[0]
                        slots=64*64+budget
                    else:
                        ns,ticks,out,_,_=serve(decoder,kv,y,caps,8,'refill',stop)
                        slots=64*96
                    assert ticks==expected[page,budget]
                    if rep>=0:
                        w.writerow([profile,block,rep,page,budget,slots*1152,ticks,int((out!=ref).sum()),ns])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_pages(tmp))
