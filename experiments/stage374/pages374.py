"""Replay private prefixes with a shared, bounded pool of generated KV pages."""
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent


def traces():
    for stage in (371,372):
        with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as f:
            for r in csv.DictReader(f):
                if (r['width'],r['rep'],r['policy'])==('8','0','refill'):
                    yield (stage,r['profile'],r['block']),list(map(int,r['lengths'].split())),int(r['ticks'])


def replay(lens,page,budget,policy,observe=None,*,max_length=32):
    capacity=budget//page
    assert max(lens)<=max_length<=32
    full=(max_length-1+page-1)//page
    assert capacity>=full
    free=list(reversed(range(capacity)))
    queue=iter(i for i,n in enumerate(lens) if n>1)
    lanes={}
    pages=[[] for _ in lens]
    done=[0]*len(lens)
    ticks=blocked=peak=alloc=slack=0
    while True:
        for lane in range(8):
            if lane not in lanes:
                i=next(queue,None)
                if i is None:
                    break
                lanes[lane]=i
        if not lanes:
            break
        order=sorted(lanes,key=lanes.get)
        oldest=lanes[order[0]]
        running=[]
        for lane in order:
            i=lanes[lane]
            target={'reserve':full,'oracle':(lens[i]-2)//page+1,
                    'grow':done[i]//page+1}[policy]
            need=target-len(pages[i])
            guard=full-len(pages[oldest]) if policy=='grow' and i!=oldest else 0
            if need and need+guard>len(free):
                blocked+=1
                continue
            for _ in range(need):
                pages[i].append(free.pop())
                alloc+=1
            done[i]+=1
            running.append(lane)
        assert running and (policy=="oracle" or order[0] in running)
        ticks+=1
        used=capacity-len(free)
        peak=max(peak,used)
        slack+=used*page-sum(done[i] for i in lanes.values())
        if observe:
            observe([(lane,done[lanes[lane]],pages[lanes[lane]]) for lane in running])
        for lane in running:
            i=lanes[lane]
            if done[i]==lens[i]-1:
                free.extend(reversed(pages[i]))
                pages[i].clear()
                del lanes[lane]
    assert sorted(free)==list(range(capacity)) and done==[n-1 for n in lens]
    return ticks,blocked,peak*page,alloc,slack


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('stage profile block page budget policy steps base ticks blocked peak alloc slack'.split())
        for key,lens,base in traces():
            for page in (1,2,4,8,16,32):
                for budget in (32,64,96,128,160,192,224,256):
                    for policy in ('reserve','grow','oracle'):
                        result=replay(lens,page,budget,policy)
                        if budget==256:
                            assert result[0]==base
                        w.writerow([*key,page,budget,policy,sum(lens)-64,base,*result])
