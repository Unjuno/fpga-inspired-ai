"""Compile, pack and compare single-token paths against the PyTorch cache."""
from pathlib import Path
import csv
import ctypes as C
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage340'))
from decode340 import T,setup,corpus,backbone,head,cluster,MODES
WIDTHS = (1,8,16,32,96)


def build(folder):
    so = str(Path(folder)/'step.so')
    subprocess.run(['g++','-O3','-std=c++17','-march=native','-ffp-contract=off','-fPIC','-shared',
                    str(ROOT/'step.cpp'),'-o',so],check=True)
    api = C.CDLL(so)
    ptr = C.c_void_p
    api.advance.argtypes = [C.c_int,ptr,ptr,C.c_int,ptr,C.c_int,ptr,ptr]
    api.advance.restype = C.c_int
    return api


def pack(model,width):
    def tile(w):
        return w.reshape(-1,width,w.size(1)).transpose(1,2).reshape(-1)
    data = []
    for b in model.blocks:
        assert not b.n1.fold and not b.n2.fold
        data.extend([b.n1.g,tile(b.att.pack.weight),tile(b.att.o.weight),
                     b.n2.g,tile(b.ff.pack.weight),tile(b.ff.down.weight)])
    assert not model.norm.fold
    weights = T.cat(data+[model.norm.g]).contiguous()
    assert weights.numel()==3*(82944+192)+96 and weights.dtype==T.float32
    return weights


def cache():
    kv = T.empty(3,2,1,2,96,24)
    return kv,[(layer[0],layer[1]) for layer in kv]


def advance(api,width,weights,model,token,pos,kv,out):
    ret = api.advance(width,weights.data_ptr(),model.emb.weight.data_ptr(),int(token),
                      model.blocks[0].att.cis.data_ptr(),pos,kv.data_ptr(),out.data_ptr())
    assert ret==0


@T.inference_mode()
def main(api):
    model,params = setup(116)
    names,rows = corpus(ROOT.parent/'stage329')
    weights = {w:pack(model,w) for w in WIDTHS}
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['input','window','width','step','max_error','byte_flips','winner_flip','row_error'])
        for i in range(0,len(rows),8):
            kv,state = cache()
            backbone(model,rows[i:i+1,:64],state)
            banks = {w:kv.clone() for w in WIDTHS}
            for pos in range(64,95):
                seq = rows[i:i+1,:pos+1]
                ref = backbone(model,seq,state)
                expected = head(ref,params,'reference',seq)[-1]
                for w in WIDTHS:
                    y = T.empty_like(ref)
                    advance(api,w,weights[w],model,rows[i,pos],pos,banks[w],y)
                    if w==1:
                        baseline = y
                    assert T.isfinite(y).all()
                    error = float((ref-y).abs().max())
                    diff = int((cluster.quantize(ref)!=cluster.quantize(y)).sum())
                    flip = int(head(y,params,'reference',seq)[-1]!=expected)
                    writer.writerow([*names[i],w,pos-63,error,diff,flip,float((baseline-y).abs().max())])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
