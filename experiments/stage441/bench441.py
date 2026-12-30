"""Time batched replay of recorded hidden states without prefill or KV updates."""
from pathlib import Path
import sys
import tempfile
import csv
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage439'))
from sparse439 import T,Decoder,corpus,pack,generate,build,backbone,project,MODES


def capture(dec,rows,block):
    w,masks=pack(dec)
    hidden=T.empty(16,32,96)
    for i in range(16):
        start=block*64+i
        y=backbone(dec.args[0],rows[start:start+1,:64],dec.step.state).contiguous()
        generate(dec,'base',y,w,masks,hidden[i])
    return hidden.flatten(0,1)


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('seed block score rep mode rows ns changed_values flips'.split())
        for seed in (116,117,118):
            dec=Decoder(api,seed)
            w,masks=pack(dec)
            for block in range(4):
                y=capture(dec,rows,block)
                _,ref,ids,_=project(dec,'base',y,w,masks)
                for score in (0,1):
                    modes=list(MODES)
                    for rep in range(-1,len(modes)):
                        for mode in modes[rep:]+modes[:rep]:
                            _,v,out,ns=project(dec,mode,y,w,masks,score)
                            if rep>=0:
                                wr.writerow([seed,block,score,rep,mode,len(y),ns,int((ref!=v).sum()),
                                             int((ids!=out).sum()) if score else ''])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
