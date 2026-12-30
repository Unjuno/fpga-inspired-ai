"""Veto repetitions in both the cache path and final neural argmax."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage224'))
from guard import evaluate,T


def blocked(seq,k,span):
    prefix = seq[len(seq)-k+1:]
    return {seq[i+k-1] for i in range(max(0,len(seq)-span),len(seq)-k+1)
            if seq[i:i+k-1]==prefix}


def decide(mode,seq,streak,alt,base,z):
    k = int(mode[-1])
    forbidden = blocked(seq,k,8 if mode.startswith('short') else 32)
    if alt>=0 and alt not in forbidden and (not mode.startswith('cap') or streak<2):
        return alt,True
    if base in forbidden:
        z[list(forbidden)] = T.iinfo(z.dtype).min
        base = int(z.argmax())
    return base,False


MODES = ['both2','both3','both4','cap3','short3']
if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT,MODES,decide)
