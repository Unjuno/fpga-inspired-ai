"""Compare bounded and exact decision functions on identical histories."""
from pathlib import Path
import csv
import random
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage252'))
from bounded import Bounded,select,both


def decision(pair):
    a,n,b,m = pair
    if a<0 or n==m==1:
        return ('full',)
    if b<0:
        return 'single',a
    return 'pair',a,b


def corpus():
    names,rows = both()
    for (key,w),row in zip(names,rows.tolist()):
        yield 'earlier' if int(key.split('_')[0])<124 else 'newer',key,w,row
    rng = random.Random(254)
    for size in (2,3,4):
        for i in range(128):
            yield 'stress',str(size),i,[rng.randrange(size) for _ in range(96)]


def main():
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('group source window mode queries clipped state_diff path_diff decision_diff'.split())
        for group,key,w,row in corpus():
            for mode in ('n2','n3','n4','n8','n62','o4'):
                state = Bounded(row[:64],mode)
                clipped = changed = paths = decisions = 0
                for token in row[64:]:
                    bits = select(state.levels)
                    exact = state.reduce_mask(bits)
                    alt = state.pair()
                    clipped += bits.bit_count()>state.width
                    changed += alt!=exact
                    paths += decision(alt)[0]!=decision(exact)[0]
                    decisions += decision(alt)!=decision(exact)
                    state.advance(token)
                out.writerow([group,key,w,mode,32,clipped,changed,paths,decisions])


if __name__=='__main__':
    main()
