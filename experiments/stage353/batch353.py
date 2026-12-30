"""Validate streamed weight broadcast against sequential Stage 350 decoding."""
from pathlib import Path
import sys
import csv
import ctypes as C
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage350'))
from fused350 import T,Decoder,compile_api,MODES,corpus,backbone,blocked

TILES = (-1,0,16,32,48,96)
STREAMS = (1,2,4,8)


def build(folder,flags=(),source=ROOT/'reuse.cpp'):
    if 'avx512f' not in Path('/proc/cpuinfo').read_text():
        raise RuntimeError('Requires AVX-512F')
    api = compile_api(folder,source,flags)
    p,i = C.c_void_p,C.c_int
    api.batch.argtypes = [p,i,i,p,i,p,p,p,p]
    api.batch.restype = i
    return api


def prefill(decoder,rows):
    n = len(rows)
    kv = T.zeros(n,3,2,2,96,24)
    state = [(kv[:,i,0],kv[:,i,1]) for i in range(3)]
    hidden = backbone(decoder.args[0],rows[:,:64],state)
    return kv,hidden.contiguous()


def run(decoder,tile,pos,ids,kv,y,bans,out):
    status = decoder.api.batch(decoder.ptrs,len(ids),tile,ids.data_ptr(),pos,kv.data_ptr(),
                               y.data_ptr(),bans.data_ptr(),out.data_ptr())
    if status:
        raise ValueError((tile,pos,status))


@T.inference_mode()
def validate(api):
    decoder = Decoder(api,116)
    names,rows = corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['streams','batch','tile','step','hidden_error','cache_error','id_flips'])
        for n in STREAMS:
            for b in range(4):
                group = rows[128*b:128*b+n]
                kv,y = prefill(decoder,group)
                states = {w:(kv.clone(),y.clone(),T.empty(n,dtype=T.int32)) for w in TILES}
                bans = T.zeros(n,2048,dtype=T.uint8)
                for pos in range(63,95):
                    ids = group[:,pos].int().contiguous()
                    for w,(bank,hidden,wins) in states.items():
                        run(decoder,w,pos,ids,bank,hidden,bans,wins)
                        base,ref,expected = states[-1]
                        out.writerow([n,b,w,pos-63,float((hidden-ref).abs().max()),
                                      float((bank-base).abs().max()),int((wins!=expected).sum())])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        validate(build(tmp))
