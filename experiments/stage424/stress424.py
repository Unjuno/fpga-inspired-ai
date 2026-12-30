"""Inspect reachable chains and free bits during long randomized runs."""
from pathlib import Path
from random import Random
import sys
import tempfile
import csv
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage422'))
from pool422 import design,simulate,TB

MONITOR="""
integer k,ptr,hops,total;
reg [NODES-1:0] seen;
task check_pool;
begin
    seen=0; total=0;
    for(k=0;k<6;k=k+1) begin
        if(dut.present[k]) begin
            ptr=dut.head[k];
            for(hops=0;hops<NODES;hops=hops+1) begin
                if((^ptr)===1'bx || ptr>=NODES || seen[ptr]) $fatal(1,"invalid chain %d",i);
                seen[ptr]=1;
                total=total+1;
                if(ptr==dut.tail[k]) hops=NODES;
                else ptr=dut.link[ptr];
            end
            if(ptr!==dut.tail[k]) $fatal(1,"missing tail %d",i);
        end
    end
    if((~seen)!==dut.available || total!==dut.used || total>LIMIT)
        $fatal(1,"free map %d",i);
end
endtask
"""


def stress(slots,seed):
    rng=Random(seed)
    lines=[]
    sent=issued=full=single=bursts=0
    for frame in range(5):
        lines.append([1]+[0]*7)
        queues=[[] for _ in range(6)]
        busy={}
        pending=None
        turn=t=0
        while t<2048 or pending is not None or any(queues) or busy:
            if pending is None and t<2048 and rng.random()<[1,.93,.35,.8,1][frame]:
                context=[0,rng.randrange(2),rng.randrange(6),(t//50)%6,rng.randrange(6)][frame]
                pending=(sent%128)*8+context
            push=int(pending is not None)
            item=pending or 0
            eligible=[(turn+i)%6 for i in range(6)]
            win=next((k for k in eligible if queues[k] and k not in busy),None)
            due=[k for k,v in busy.items() if v<=t]
            retired=rng.choice(due) if due else 0
            used=sum(map(len,queues))
            ready=int(used<slots or win is not None)
            picked=0
            if win is not None:
                if push and item%8==win and len(queues[win])==1:
                    single+=1
                picked=queues[win].pop(0)
                busy[win]=t+rng.randint(1,15)
                issued+=1
                turn=(win+1)%6
            if push and ready:
                full+=int(used==slots)
                queues[item%8].append(item)
                sent+=1
                pending=None
            if due:
                del busy[retired]
            bursts+=int(push and not ready)
            lines.append([0,push,item,int(bool(due)),retired,ready,int(win is not None),picked])
            t+=1
    assert issued==sent
    # Check final drain state before ending simulation.
    lines.append([0,0,0,0,0,1,0,0])
    return lines,[len(lines),sent,full,single,bursts]


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('slots extra seed cycles sent full_exchange singleton_replace stalls'.split())
        for slots in (12,24):
            for seed in (424,425,426):
                lines,stats=stress(slots,seed)
                for extra in (0,1):
                    with tempfile.TemporaryDirectory() as tmp:
                        path=Path(tmp)
                        (path/'vectors').write_text(''.join(' '.join(map(str,x))+'\n' for x in lines))
                        tb=TB.replace('initial begin',MONITOR+'initial begin').replace('CYCLES',str(len(lines)))
                        tb=tb.replace('NODES',str(slots+extra)).replace('LIMIT',str(slots))
                        tb=tb.replace('if(r!=8','if(!reset) check_pool;\n        if(r!=8')
                        simulate(path,design(slots,extra),tb)
                        w.writerow([slots,extra,seed,*stats])
                        f.flush()
