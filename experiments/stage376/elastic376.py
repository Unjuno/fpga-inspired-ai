"""Issue at most one ordered read per stream and bank, longest remaining first."""
from pathlib import Path
from functools import lru_cache
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'stage375'))
from banks375 import run


@lru_cache(8192)
def elastic(streams):
    pos=[0]*len(streams)
    cycles=0
    remaining=sum(map(len,streams))
    while remaining:
        winners={}
        for i,s in enumerate(streams):
            if pos[i]==len(s):
                continue
            bank=s[pos[i]]
            j=winners.get(bank)
            if j is None or len(s)-pos[i]>len(streams[j])-pos[j]:
                winners[bank]=i
        for i in winners.values():
            pos[i]+=1
        remaining-=len(winners)
        cycles+=1
    return cycles


if __name__=='__main__':
    run(376,elastic)
