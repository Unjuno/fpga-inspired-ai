"""One fresh Linux child per full inference, inheriting the same loaded model."""
import csv
import os
import sys
import tempfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage386'))
sys.path.insert(0,str(ROOT.parent/'stage388'))
from scratch386 import T,Decoder,compile_pages,corpus,prepare,packed,scratch,run
from direct384 import serve
from bounds388 import profiles,bound


def memory():
    fields={}
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith(('VmRSS:','VmHWM:')):
            fields[line.split(':')[0]]=int(line.split()[1])
    return fields['VmRSS'],fields['VmHWM']


def child(decoder,batch,caps,policy,size,path):
    start,initial=memory()
    fn={'dense':prepare,'pack':packed,'max':scratch,'top':scratch}[policy]
    pre,y=fn(decoder,batch)
    mid,mid_peak=memory()
    if policy=='dense':
        _,ticks,out,_,_=serve(decoder,pre,y,caps,8,'refill')
    else:
        pool=T.empty(12,size,24)
        _,stats,out,_=run(decoder,(None,pre,pool),y,caps,-1,8,size,8 if policy=='top' else 7,False)
        ticks=stats[0]
    end,peak=memory()
    with path.open('w') as f:
        print(start,initial,mid,mid_peak,end,peak,ticks,file=f)
        print(*out.flatten().tolist(),file=f)


@T.inference_mode()
def main(api,tmp):
    assert T.get_num_threads()==1
    decoder=Decoder(api,116)
    _,rows=corpus(ROOT.parent/'stage352')
    path=Path(tmp)/'child.txt'
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('block profile policy budget start initial mid mid_peak end peak ticks flips'.split())
        for block in range(4):
            batch=rows[64*block:64*block+64]
            for profile,limits in profiles(block):
                caps=T.tensor(limits,dtype=T.int32)
                for policy in ('dense','pack','max','top'):
                    size={'dense':0,'pack':128,'max':256,'top':bound(limits)}[policy]
                    pid=os.fork()
                    if pid==0:
                        try:
                            child(decoder,batch,caps,policy,size,path)
                        except BaseException:
                            import traceback
                            traceback.print_exc()
                            os._exit(1)
                        os._exit(0)
                    assert os.waitpid(pid,0)[1]==0
                    stats,out=path.read_text().splitlines()
                    if policy=='dense':
                        ref=out.split()
                    assert len(out.split())==len(ref)==2048
                    w.writerow([block,profile,policy,size,*stats.split(),sum(a!=b for a,b in zip(ref,out.split()))])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_pages(tmp),tmp)
