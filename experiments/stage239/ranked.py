"""Allocate neural pair comparisons by counter state during greedy decoding."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage235'))
from dual import Dual
from adaptive import evaluate


def rank(state,scores):
    a,n,b,m = state.pair()
    if b<0:
        return a,a>=0
    if state.mode=='fallback':
        return a,False
    if state.mode=='tie' and n!=m:
        return (a if n>m else b),True
    if state.mode=='conflict' and n>=m:
        return a,True
    if state.mode=='minimum' and n==m==1:
        return a,False
    return (b if scores[b]>scores[a] else a),True


if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT,('rerank','tie','conflict','minimum','fallback'),Dual,rank=rank)
