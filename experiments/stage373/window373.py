"""Trace replay with a finite in-order retirement window."""
from pathlib import Path
import csv
ROOT=Path(__file__).resolve().parent


def replay(lengths,width,window):
    first=issued=tick=peak=wait=0
    active={}
    ready={}
    while first<len(lengths):
        while first in ready:
            wait+=tick-ready.pop(first)
            first+=1
        if first==len(lengths):
            break
        while issued<min(len(lengths),first+window):
            work=lengths[issued]-1
            if work:
                if len(active)==width:
                    break
                active[issued]=tick+work
            else:
                ready[issued]=tick
            issued+=1
        if first in ready:
            continue
        peak=max(peak,len(ready))
        tick=min(active.values())
        for i in list(active):
            if active[i]==tick:
                ready[i]=active.pop(i)
    return tick,peak,wait


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('stage block profile width window steps ticks peak_pending wait_ticks'.split())
        for stage in (371,372):
            with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as src:
                for r in csv.DictReader(src):
                    if r['policy']!='refill' or r['rep']!='0':
                        continue
                    width=int(r['width'])
                    lengths=list(map(int,r['lengths'].split()))
                    for window in (width,2*width,4*width,64):
                        result=replay(lengths,width,window)
                        if window==64:
                            assert result[0]==int(r['ticks'])
                        w.writerow([stage,r['block'],r['profile'],width,window,r['steps'],*result])
