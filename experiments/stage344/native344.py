"""Compare native full scan and native final certificate in the same decoder."""
from pathlib import Path
import ctypes as C
import csv
import subprocess
import sys
import tempfile
from time import perf_counter_ns
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage342'))
from skip342 import T,setup,corpus,backbone,inputs,cluster,blocked,MODES


def build(folder):
    lib = str(Path(folder)/'head.so')
    subprocess.run(['g++','-O3','-march=native','-std=c++17','-shared','-fPIC',
                    str(ROOT/'head.cpp'),'-o',lib],check=True)
    api = C.CDLL(lib)
    api.create_cache.restype = C.c_void_p
    api.destroy_cache.argtypes = [C.c_void_p]
    api.destroy_cache.restype = None
    api.evaluate.argtypes = [C.c_void_p]*8
    api.evaluate.restype = C.c_int
    return api


def decode(api,model,q,s,arrays,batch,mode,path,shared=False,stepper=backbone):
    caches = model.caches(1,96)
    seq = batch[:,:64]
    ptrs = [a.data_ptr() for a in arrays]
    cuts = cluster.MAPS['270'][1].int().contiguous()
    banned = T.zeros(2048,dtype=T.uint8)
    if shared:
        m = (1023*s/s.max()).round().int()
    cache = api.create_cache() if path!='dense' else None
    wins,skips = [],[]
    head_ns = 0
    start = perf_counter_ns()
    try:
        for t in range(32):
            hidden = stepper(model,seq,caches)
            a = perf_counter_ns()
            if shared:
                x = cluster.quantize(hidden).contiguous()
                a4 = x.view(1,24,4).transpose(0,1).unsqueeze(2)
                products = (a4*q[:,None,:,:]).sum(3,dtype=T.int32)
                v = ((products*m+256)>>9).contiguous()
                if path=='duplicate':
                    x = cluster.quantize(hidden).contiguous()
            else:
                v = inputs(hidden,q,s)[2].contiguous()
                x = cluster.quantize(hidden).contiguous() if cache else None
            if mode=='full3':
                banned.zero_()
                for token in blocked(wins,3,32):
                    banned[token] = 1
            code = api.evaluate(cache,v.data_ptr(),*ptrs,x.data_ptr() if cache else None,
                                cuts.data_ptr(),banned.data_ptr())
            head_ns += perf_counter_ns()-a
            wins.append(code%2048)
            skips.append(code//2048)
            feed = batch[:,64+t:65+t] if mode=='reference' else T.tensor([[wins[-1]]])
            seq = T.cat((seq,feed),1)
        return perf_counter_ns()-start,head_ns,wins,skips
    finally:
        api.destroy_cache(cache)


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    model,(q,s,codes,inv,index) = setup(116)
    assert codes.shape==(21,128) and index.shape==(24,2048) and inv.shape==(2048,)
    assert T.equal(codes[:,inv],index[:21]) and 0<=index.min() and index.max()<16
    arrays = [a.byte().contiguous() for a in (codes.T,inv,index.T)]
    names,rows = corpus(ROOT.parent/'stage329')
    paths = ('dense','final')
    for p in paths:
        decode(api,model,q,s,arrays,rows[:1],'full3',p)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','input','window','rep','path','elapsed_ns','head_ns','scans','skips','mismatches'])
        for rep in range(4):
            for i in range(0,len(rows),8):
                for mode in MODES:
                    runs = {p:decode(api,model,q,s,arrays,rows[i:i+1],mode,p) for p in paths[::1-2*(rep%2)]}
                    for p,(elapsed,head,wins,skips) in runs.items():
                        errors = sum(a!=b for a,b in zip(wins,runs['dense'][2]))
                        assert errors==0
                        out.writerow([mode,*names[i],rep,p,elapsed,head,32-sum(skips),sum(skips),errors])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
