"""Single-thread CPU comparison of gathered products and reconstructed GEMM."""
from pathlib import Path
from time import perf_counter_ns
import csv
import json
import random
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage153'))
from codebook import T,features,fit,cluster,restore,lookup


def main():
    assert T.get_num_threads()==1
    h,y,test = features()
    w = fit(h,y,116)
    rng = random.Random(156)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('k batch method median_ns samples_ns max_error'.split())
        for k in (16,64,256):
            c,ids = cluster(h,w,k,'activation')
            dense = restore(c,ids).contiguous()
            for batch in (1,8,64,256):
                x = test[0][1][:batch].contiguous()
                assert len(x)==batch
                methods = {'gemm':lambda:x@dense.T,
                           'lookup':lambda:lookup(x,c,ids),
                           'expand':lambda:x@restore(c,ids).T}
                ref = methods['gemm']()
                errors = {}
                samples = {name:[] for name in methods}
                for name,fn in methods.items():
                    z = fn()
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
    main()
