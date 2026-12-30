"""Simulate a streaming lookahead window against a cycle scoreboard."""
import csv
from pathlib import Path
from random import Random
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage406'))
sys.path.insert(0,str(ROOT.parent/'stage206'))
from precision406 import groups,replay
from projection import simulate,route

DEPTHS=(1,2,4,8,16,32)
TB="""module tb;
reg clk=0,reset,push,done;
reg [9:0] item;
reg [2:0] retired;
wire ready,issue;
wire [9:0] picked;
window dut(clk,reset,push,item,ready,issue,picked,done,retired);
integer f,i,r,rd,v,id;
initial begin
    f=$fopen("vectors","r");
    for(i=0;i<CYCLES;i=i+1) begin
        r=$fscanf(f,"%d %d %d %d %d %d %d %d",reset,push,item,done,retired,rd,v,id);
        #1;
        if(r!=8 || (!reset && (ready!==rd[0] || issue!==v[0] ||
           (issue && picked!==id[9:0])))) $fatal(1,"cycle %d",i);
        #1 clk=1; #1 clk=0;
    end
end
endmodule
"""


def workloads():
    data=groups()
    for path in (0,1):
        rows=list(replay(data,path,14,4))
        for seed in range(16):
            rng=Random(seed)
            jobs=[(*x[:4],rng.randrange(3,14)) for x in rows]
            keys=list(range(len(jobs)))
            rng.shuffle(keys)
            queues=[[j for j in jobs if j[0]==k] for k in range(6)]
            yield (path,'phase',seed),jobs
            yield (path,'mixed',seed),[queues[jobs[i][0]].pop(0) for i in keys]


def reference(jobs,depth):
    queue=[]
    busy={}
    t=sent=bypass=blocked=stall=0
    lines=[]
    while sent<len(jobs) or queue or busy:
        pos=next((i for i,j in enumerate(queue) if jobs[j][0] not in busy),None)
        ready=int(len(queue)<depth or pos is not None)
        push=int(sent<len(jobs))
        item=(sent<<3)|jobs[sent][0] if push else 0
        stall+=push*(1-ready)
        due=[k for k,(end,_) in busy.items() if end<=t]
        retired=min(due,key=busy.get) if due else 0
        chosen=None
        if pos is not None:
            chosen=queue.pop(pos)
            ctx=jobs[chosen][0]
            busy[ctx]=(t+jobs[chosen][4],chosen)
            bypass+=int(pos>0)
        elif queue:
            blocked+=1
        if push and ready:
            queue.append(sent)
            sent+=1
        finished=busy.pop(retired)[1] if due else None
        lines.append((push,item,finished,ready,chosen))
        t+=1
    return lines,[t,blocked,bypass,stall]


def vectors(depth,path):
    rows=[]
    cycles=0
    with (path/'vectors').open('w') as f:
        for key,jobs in workloads():
            lines,stats=reference(jobs,depth)
            rows.append([*key,depth,*stats])
            print(1,0,0,0,0,0,0,0,file=f)
            for push,item,done,ready,chosen in lines:
                print(0,push,item,int(done is not None),jobs[done][0] if done is not None else 0,
                      ready,int(chosen is not None),chosen*8+jobs[chosen][0] if chosen is not None else 0,file=f)
            cycles+=len(lines)+1
    return rows,cycles


def source(d):
    return (ROOT/'window.v').read_text().replace('D=8',f'D={d}')


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('path order seed depth cycles blocked bypasses stalls'.split())
        for d in DEPTHS:
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                rows,cycles=vectors(d,path)
                simulate(path,source(d),TB.replace('CYCLES',str(cycles)))
                w.writerows(rows)
                f.flush()
