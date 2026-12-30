"""Measure peak RSS of prefill microbatches writing a single shared prefix."""
import csv
import os
from pathlib import Path
import sys
import tempfile
from time import perf_counter_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage390'))
from memory390 import T,Decoder,compile_pages,corpus,run,memory,profiles,bound,scratch


def fill(model,rows,dest,key):
    n=len(rows)
    h=model.emb(rows[:,:64])
    for i,block in enumerate(model.blocks):
        h=block(h,(key,dest[:,i,1]),0)
        dest[:,i,0].view(n,2,24,64).copy_(key.transpose(-1,-2))
    return model.norm(h[:,-1])


def chunked(decoder,rows,width):
    if width==64:
        return scratch(decoder,rows)
    assert len(rows)==64 and 64%width==0
    pre=T.empty(64,3,2,2,64,24)
    key=T.empty(width,2,64,24)
    y=T.empty(64,96)
    for i in range(0,64,width):
        sl=slice(i,i+width)
        y[sl].copy_(fill(decoder.args[0],rows[sl],pre[sl],key))
    return pre,y


def child(decoder,rows,caps,size,width,path):
    start,initial=memory()
    pre,y=chunked(decoder,rows,width)
    _,mid=memory()
    pool=T.empty(12,size,24)
    _,stats,out,_=run(decoder,(None,pre,pool),y,caps,-1,8,size,8,False)
    _,peak=memory()
    with path.open('w') as f:
        print(start,initial,mid,peak,stats[0],file=f)
        print(*out.flatten().tolist(),file=f)


WIDTHS=[64,32,16,8,4]


@T.inference_mode()
def main(api,tmp):
    assert T.get_num_threads()==1
    decoder=Decoder(api,116)
    _,rows=corpus(ROOT.parent/'stage352')
    path=Path(tmp)/'child.txt'
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('block profile width start initial mid_peak peak ticks flips'.split())
        for block in range(4):
            for profile,limits in profiles(block):
                caps=T.tensor(limits,dtype=T.int32)
                for width in WIDTHS:
                    pid=os.fork()
                    if pid==0:
                        try:
                            child(decoder,rows[64*block:64*block+64],caps,bound(limits),width,path)
                        except BaseException:
                            import traceback
                            traceback.print_exc()
                            os._exit(1)
                        os._exit(0)
                    assert os.waitpid(pid,0)[1]==0
                    stats,out=path.read_text().splitlines()
                    if width==64:
                        ref=out.split()
                    assert len(out.split())==len(ref)==2048
                    w.writerow([block,profile,width,*stats.split(),sum(a!=b for a,b in zip(ref,out.split()))])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_pages(tmp),tmp)
