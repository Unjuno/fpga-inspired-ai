"""Per-context circular queues, with the same single ingress as Stage 410."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage410'))
from window410 import simulate,route,workloads,TB,source,reference


def model(jobs,d,shared=False,oldest=False):
    q=[[] for _ in range(6)]
    busy={}
    t=sent=stall=stranded=empty_slots=peak=turn=0
    lines=[]
    while sent<len(jobs) or any(q) or busy:
        push=int(sent<len(jobs))
        incoming=jobs[sent][0] if push else 0
        item=(sent<<3)|incoming if push else 0
        due=[k for k,(end,_) in busy.items() if end<=t]
        retired=min(due,key=busy.get) if due else 0
        choices=[k for k in range(6) if q[k] and k not in busy]
        winner=min(choices,key=lambda k:q[k][0] if oldest else (k-turn)%6,default=None)
        chosen=None
        if winner is not None:
            chosen=q[winner].pop(0)
            turn=(winner+1)%6
            busy[winner]=(t+jobs[chosen][4],chosen)
        used=sum(map(len,q))
        ready=int(used<6*d if shared else len(q[incoming])<d)
        if push and not ready:
            stall+=1
            stranded+=int(used<6*d)
            empty_slots+=6*d-used
        if push and ready:
            q[incoming].append(sent)
            sent+=1
        peak=max(peak,sum(map(len,q)))
        finished=busy.pop(retired)[1] if due else None
        lines.append((push,item,finished,ready,chosen))
        t+=1
    assert sorted(x[-1] for x in lines if x[-1] is not None)==list(range(len(jobs)))
    return lines,[t,stall,stranded,empty_slots,peak]


def src(d):
    return (ROOT/'banks.v').read_text().replace('D=2',f'D={d}')


def verify(path,d,pooled=False):
    rows=[]
    cycles=0
    with (path/'vectors').open('w') as f:
        for key,jobs in workloads():
            lines,stats=model(jobs,d,pooled,pooled)
            if pooled:
                assert lines==reference(jobs,6*d)[0]
            rows.append([*key,d,*stats])
            print(1,0,0,0,0,0,0,0,file=f)
            for push,item,done,ready,chosen in lines:
                print(0,push,item,int(done is not None),jobs[done][0] if done is not None else 0,
                      ready,int(chosen is not None),chosen*8+jobs[chosen][0] if chosen is not None else 0,file=f)
            cycles+=len(lines)+1
    simulate(path,source(6*d) if pooled else src(d),TB.replace('CYCLES',str(cycles)))
    return rows


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('path order seed depth cycles stalls stranded unused_slot_cycles peak'.split())
        for d in (1,2,4,8):
            with tempfile.TemporaryDirectory() as tmp:
                w.writerows(verify(Path(tmp),d))
                f.flush()
