"""A bounded shared ingress before private ring buffers, simulated only."""
from pathlib import Path
import csv
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage415'))
from banks415 import workloads,model


def hybrid(jobs,d,extra,events=None):
    head=[]
    queues=[[] for _ in range(6)]
    busy={}
    tick=sent=skips=stall=turn=0
    issued=[[] for _ in range(6)]
    while sent<len(jobs) or head or busy or any(queues):
        due=[k for k,(end,_) in busy.items() if end<=tick]
        chosen=None
        for i in range(6):
            k=(turn+i)%6
            if queues[k] and k not in busy:
                j=queues[k].pop(0)
                chosen=j
                issued[k].append(j)
                busy[k]=(tick+jobs[j][4],j)
                turn=(k+1)%6
                break
        # At most one transfer and one new admission per cycle.
        for i,j in enumerate(head):
            queue=queues[jobs[j][0]]
            if len(queue)<d:
                skips+=int(i>0)
                queue.append(head.pop(i))
                break
        if events is not None:
            push=int(sent<len(jobs))
            item=sent*8+jobs[sent][0] if push else 0
            retired=min(due,key=busy.get) if due else 0
            picked=chosen*8+jobs[chosen][0] if chosen is not None else 0
            events.append([0,push,item,int(bool(due)),retired,int(len(head)<extra),int(chosen is not None),picked])
        if sent<len(jobs):
            if len(head)<extra:
                head.append(sent)
                sent+=1
            else:
                stall+=1
        if due:
            busy.pop(min(due,key=busy.get))
        tick+=1
    for k in range(6):
        assert issued[k]==[j for j,job in enumerate(jobs) if job[0]==k]
    return tick,stall,skips


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('path order seed slots depth extra cycles stalls skips'.split())
        for key,jobs in workloads():
            for slots in (12,24,48):
                for d in range(1,slots//6):
                    extra=slots-6*d
                    w.writerow([*key,slots,d,extra,*hybrid(jobs,d,extra)])
