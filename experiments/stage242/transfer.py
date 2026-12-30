"""Evaluate prompt-only cache transfer to the new source snapshot."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage241'))
from pending import Delayed, evaluate, rank
from guard import corpus
from aggregate_guard import report


def snapshot():
    names,truth = corpus(ROOT)
    assert len(names)==324 and all(228<=int(k.split("_")[0])<240 for k,_ in names)
    return names,truth


def select(state,scores):
    if state.delay==-1:
        return state.pair()[0],False
    return rank(state,scores)


if __name__=='__main__':
    modes = (-1,0,4,16,32)
    if len(sys.argv)>1:
        evaluate(int(sys.argv[1]),ROOT,modes,Delayed,rank=select,dataset=snapshot)
    else:
        report(ROOT,len(modes),324)
