"""Single-port suffix reads, with a barrier after each logical KV index."""
import csv
from functools import lru_cache
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage374'))
from pages374 import traces,replay


def addresses(running,page,banks,layout):
    streams=[]
    for lane,n,pages in running:
        stream=[]
        for k in range(n):
            frame=pages[k//page]
            address=frame*page+k%page
            # Rotate banks within each physical bank row. Keep row bits intact.
            shift={'linear':0,'xor':address//banks,'lane':lane}[layout]
            span=min(page,banks)
            bank=(address^shift)%banks if layout=='xor' else (address-address%span+(address+shift)%span)%banks
            stream.append(bank)
        streams.append(tuple(stream))
    return tuple(streams)


@lru_cache(8192)
def barrier(streams):
    total=0
    for k in range(max(map(len,streams))):
        load=[0]*8
        for s in streams:
            if k<len(s):
                load[s[k]]+=1
        total+=max(load)
    return total


def run(stage,service):
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('stage profile block page budget banks layout ticks reads ideal serial cycles'.split())
        for key,lens,base in traces():
            for page in (4,8,16):
                for budget in (128,256):
                    records=[]
                    def save(running):
                        records.append([(lane,n,tuple(p)) for lane,n,p in running])
                    ticks=replay(lens,page,budget,'grow',save)[0]
                    reads=sum(n for row in records for _,n,_ in row)
                    assert reads==sum(n*(n-1)//2 for n in lens)
                    ideal=sum(max(n for _,n,_ in row) for row in records)
                    for banks in (4,8):
                        for layout in ('linear','xor','lane'):
                            streams=[addresses(row,page,banks,layout) for row in records]
                            serial=sum(map(barrier,streams))
                            cycles=sum(map(service,streams))
                            w.writerow([*key,page,budget,banks,layout,ticks,reads,ideal,serial,cycles])


if __name__=='__main__':
    run(375,barrier)
