"""Interleave the same service demands at progressively shorter job spans."""
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import csv
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage551'))
from phase551 import trial, POLICIES, CONTROLS, PAIRS


def evaluate(job):
    m,pair,s,span = job
    trace,caps = trial(m,100,pair,s,span)
    return (*job,len(trace),sum(b<a for a,b in zip(caps,caps[1:])))


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f, ProcessPoolExecutor(4) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('policy pair seed span cycles closed'.split())
        jobs = ((m,k,s,b) for m in POLICIES+CONTROLS for k in PAIRS
                for s in range(139,171) for b in (1,2,4,8,16))
        out.writerows(pool.map(evaluate,jobs,chunksize=32))
