"""Compare the native tiled path with projected and fully fused calls."""
from pathlib import Path
import ctypes as C
import csv
import sys
import subprocess
import tempfile
from time import perf_counter_ns
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage348'))
from bench348 import Native,T,config,pack,corpus,MODES,decode,backbone
from native344 import blocked,cluster


def compile_api(folder,source=ROOT/'fuse.cpp',flags=()):
    so = str(Path(folder)/'fuse.so')
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-shared','-fPIC',
                    *flags,str(source),'-o',so],check=True)
    api = C.CDLL(so)
    p,i = C.c_void_p,C.c_int
    for name,result,args in [('create_cache',p,[]),('destroy_cache',None,[p]),
                             ('advance',i,[i,p,p,i,p,i,p,p]),('evaluate',i,[p]*8),
                             ('predict',i,[p,p,p,p,i,i,p]),('project_head',None,[p]*4)]:
        fn = getattr(api,name)
        fn.argtypes,fn.restype = args,result
    return api


class Decoder:
    def __init__(self,api,seed):
        self.api = api
        self.args = config(seed)
        model,q,s,arrays = self.args
        self.step = Native(api,96,pack(model,96))
        self.data = [self.step.weights,model.emb.weight,model.blocks[0].att.cis,q,
                     (1023*s/s.max()).round().int(),cluster.MAPS['270'][1].int(),*arrays]
        assert all(a.is_contiguous() for a in self.data)
        assert q.dtype==T.int32 and q.shape==(24,16,4) and q.abs().max()<=31
        self.ptrs = (C.c_void_p*9)(*(a.data_ptr() for a in self.data))

    def run(self,batch,mode,path):
        if path=='0':
            elapsed,_,wins,skips = decode(self.api,*self.args,batch,mode,'dense',True,self.step)
            return elapsed,wins,skips
        api,model = self.api,self.args[0]
        cache = api.create_cache() if path=='skip' else None
        banned = T.zeros(2048,dtype=T.uint8)
        kv = self.step.kv.data_ptr()
        wins,skips = [],[]
        start = perf_counter_ns()
        try:
            hidden = backbone(model,batch[:,:64],self.step.state).contiguous()
            ptr = hidden.data_ptr()
            for t in range(32):
                token = int(batch[0,63+t]) if mode=='reference' or not t else wins[-1]
                if mode=='full3':
                    banned.zero_()
                    for j in blocked(wins,3,32):
                        banned[j] = 1
                if path=='split' and t:
                    status = api.advance(96,*self.ptrs[:2],token,self.ptrs[2],63+t,kv,ptr)
                    assert status==0
                code = api.predict(self.ptrs,cache,kv,ptr,token,63 if path=='split' else 63+t,banned.data_ptr())
                assert 0<=code<4096
                wins.append(code%2048)
                skips.append(code//2048)
            return perf_counter_ns()-start,wins,skips
        finally:
            api.destroy_cache(cache)


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    decoder = Decoder(api,116)
    names,rows = corpus(ROOT.parent/'stage329')
    paths = ['0','split','fused','skip']
    for p in paths:
        decoder.run(rows[:1],'full3',p)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','input','window','rep','path','elapsed_ns','skips','flips'])
        for rep in range(8):
            order = paths if rep<4 else paths[::-1]
            k = rep%4
            for i in range(0,len(rows),8):
                for mode in MODES:
                    runs = {p:decoder.run(rows[i:i+1],mode,p) for p in order[k:]+order[:k]}
                    for p,(elapsed,wins,skips) in runs.items():
                        flips = sum(a!=b for a,b in zip(wins,runs['0'][1]))
                        assert not flips
                        out.writerow([mode,*names[i],rep,p,elapsed,sum(skips),flips])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_api(tmp))
