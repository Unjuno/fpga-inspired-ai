"""Paired frozen-state and free-running checks of sparse head projections."""
from pathlib import Path
import csv
import ctypes as C
import sys
import tempfile
from time import perf_counter_ns as now
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage350'))
from fused350 import T,Decoder,compile_api,backbone,corpus

# Cutoffs are inclusive. -1 keeps zeros in the operation count.
MODES={'base':(-1,-1),'vec':(-1,-1),'x0':(0,-1),'w0':(-1,0),
       'both':(0,0),'x1':(1,-1),'x4':(4,-1),'w1':(0,1)}


def build(tmp):
    assert 'avx512f' in Path('/proc/cpuinfo').read_text()
    api=compile_api(tmp,ROOT/'sparse.cpp')
    p,i=C.c_void_p,C.c_int
    api.heads.argtypes=[p,i,i]+[p]*6
    api.rollout.argtypes=[p,i]+[p]*6
    api.heads.restype=api.rollout.restype=None
    return api


def pack(dec):
    w=dec.data[3].reshape(24,16,4).transpose(1,2).contiguous().view(96,16)
    masks={k:((w.abs()>k).long()*(1<<T.arange(16))).sum(1).to(T.uint16) for k in (-1,0,1)}
    return w,masks


def project(dec,mode,y,w,masks,winners=True):
    n=len(y)
    x=T.empty(n,96,dtype=T.int32)
    v=T.empty(n,384,dtype=T.int32)
    out=T.empty(n,dtype=T.int32)
    args=(dec.ptrs,list(MODES).index(mode),n,y.data_ptr(),w.data_ptr(),
          masks[MODES[mode][1]].data_ptr(),x.data_ptr(),v.data_ptr(),out.data_ptr() if winners else None)
    start=now()
    dec.api.heads(*args)
    return x,v,out,now()-start


def generate(dec,mode,y,w,masks,trace=None):
    hidden=y.clone()
    out=T.empty(32,dtype=T.int32)
    args=(dec.ptrs,list(MODES).index(mode),hidden.data_ptr(),dec.step.kv.data_ptr(),
          w.data_ptr(),masks[MODES[mode][1]].data_ptr(),out.data_ptr(),trace.data_ptr() if trace is not None else None)
    start=now()
    dec.api.rollout(*args)
    return out,now()-start


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f, (ROOT.parent/'stage440'/'raw.csv').open('w') as g:
        fixed,live=[csv.writer(file,lineterminator='\n') for file in (f,g)]
        fixed.writerow('seed block mode positions kept_macs vectors changed_values max_error flips'.split())
        live.writerow('seed window rep mode flips first ns'.split())
        for seed in (116,117,118):
            dec=Decoder(api,seed)
            w,masks=pack(dec)
            for block in range(4):
                states=T.empty(16,32,96)
                refs=[]
                for j in range(16):
                    idx=block*64+j
                    batch=rows[idx:idx+1]
                    y=backbone(dec.args[0],batch[:,:64],dec.step.state).contiguous()
                    ref,_=generate(dec,'base',y,w,masks,states[j])
                    assert ref.tolist()==dec.run(batch,'greedy','fused')[1]
                    refs.append(ref)
                    modes=list(MODES)
                    for rep in range(-1,4):
                        k=(idx+rep)%len(modes)
                        for mode in modes[k:]+modes[:k]:
                            out,ns=generate(dec,mode,y,w,masks)
                            diff=(out!=ref).nonzero().flatten()
                            if rep>=0:
                                live.writerow([seed,idx,rep,mode,len(diff),int(diff[0]) if len(diff) else 32,ns])
                hidden=states.flatten(0,1)
                for mode,(xt,wt) in MODES.items():
                    x,v,out,_=project(dec,mode,hidden,w,masks)
                    if mode=='base':
                        v0=v
                        ref=T.cat(refs)
                    xp=x*(x.abs()>xt)
                    wp=w*(w.abs()>wt)
                    sums=(xp.view(-1,24,4,1)*wp.view(24,4,16)).sum(2)
                    expected=((sums*dec.data[4].reshape(1,24,1)+256)>>9).flatten(1)
                    assert T.equal(v,expected)
                    kept=int(((x.abs()>xt).sum(0)*(w.abs()>wt).sum(1)).sum())
                    err=(v-v0).abs()
                    fixed.writerow([seed,block,mode,len(x),kept,int((x.abs()>xt).sum()),
                                    int((err!=0).sum()),int(err.max()),int((out!=ref).sum())])
                f.flush()
                g.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
