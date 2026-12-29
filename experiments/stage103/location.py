"""Where is a limited reciprocal square root most damaging?"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage102'))
from rsqrt import trial,evaluate,variant


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    for address,steps in ((3,0),(3,1),(5,0),(5,1)):
        for location in ('n1','n2','norm','all'):
            variants[1<<address,steps,location] = variant(dense,address,'split',steps,location)
    evaluate(dense,variants,'entries steps location',ROOT/'raw.csv')


if __name__=='__main__':
    main()
