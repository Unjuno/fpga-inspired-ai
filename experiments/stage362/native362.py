"""Move the 32-step feedback loop and trigram blocking into one native call."""
from pathlib import Path
import ctypes as C
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage359'))
from pipe359 import Slot,T,TILE,MODES,bench,build,clock,cpu


class NativeSlot(Slot):
    @T.inference_mode()
    def decode(self,decoder,tokens,mode,wins):
        a,c = clock(),cpu()
        n = len(self.kv)
        status = decoder.api.rollout32(decoder.ptrs,n,TILE[n],MODES.index(mode),
                                       tokens.data_ptr(),self.kv.data_ptr(),self.y.data_ptr(),wins.data_ptr())
        if status:
            raise ValueError(status)
        return a,clock(),cpu()-c


def compile_native(folder):
    api = build(folder,source=ROOT/'roll.cpp')
    p,i = C.c_void_p,C.c_int
    api.rollout32.argtypes = [p,i,i,i,p,p,p,p]
    api.rollout32.restype = i
    return api


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        paths = ('direct','pingpong','dual','cpp_direct','cpp_pingpong','cpp_dual')
        bench(compile_native(tmp),ROOT,paths,(1,4),MODES,(12,),6,offset=200,native=NativeSlot)
