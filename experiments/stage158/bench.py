"""Time a fused CPU projection with byte indices."""
import ctypes as C
from pathlib import Path
import csv
import random
import json
import subprocess
import sys
import tempfile
from time import perf_counter_ns
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage153'))
from codebook import T,features,fit,cluster,restore,lookup


def run(lib):
    assert T.get_num_threads()==1
    project = lib.project
    project.argtypes = [C.c_void_p]*4+[C.c_int]*2
    project.restype = None
    h,y,test = features()
    w = fit(h,y,116)
    rng = random.Random(158)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('k batch method median_ns samples_ns max_error'.split())
        for k in (16,64,256):
            c,ids = cluster(h,w,k,'activation')
            dense = restore(c,ids).contiguous()
            table = c.transpose(1,2).contiguous()
            index = ids.T.to(T.uint8).contiguous()
            assert T.equal(index.T.long(),ids)
            for batch in (1,8,64,256):
                x = test[0][1][:batch].contiguous()
                assert x.shape==(batch,96) and table.shape==(24,4,k) and index.shape==(2048,24)
                assert x.dtype==table.dtype==T.float32
                result = T.empty(batch,2048)
                args = [z.data_ptr() for z in (x,table,index,result)]+[batch,k]
                methods = {'gemm':lambda:T.mm(x,dense.T,out=result),
                           'lookup':lambda:lookup(x,c,ids),
                           'fused':lambda:project(*args)}
                ref = x@dense.T
                samples = {name:[] for name in methods}
                errors = {}
                for name,fn in methods.items():
                    result.fill_(float('nan'))
                    z = fn()
                    if name=='fused':
                        z = result
                    T.testing.assert_close(z,ref,rtol=1e-5,atol=2e-5)
                    errors[name] = float((z-ref).abs().max())
                for rep in range(36):
                    names = list(methods)
                    rng.shuffle(names)
                    for name in names:
                        fn = methods[name]
                        start = perf_counter_ns()
                        fn()
                        elapsed = perf_counter_ns()-start
                        if rep>=5:
                            samples[name].append(elapsed)
                for name,v in samples.items():
                    out.writerow([k,batch,name,sorted(v)[15],json.dumps(v),errors[name]])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        so = Path(tmp)/'kernel.so'
        subprocess.run(['g++','-O3','-march=native','-fPIC','-shared',str(ROOT/'fused.cpp'),'-o',str(so)],check=True)
        run(C.CDLL(str(so)))
