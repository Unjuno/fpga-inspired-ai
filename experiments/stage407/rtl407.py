"""Scoreboard test with delayed, out-of-order feedback and routed width sweep."""
from pathlib import Path
import csv
import random
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
sys.path.insert(0,str(ROOT.parent/'stage406'))
from projection import simulate,route
from precision406 import State,groups,replay

TB="""module tb;
reg clk=0,reset,valid,done;
reg [2:0] ctx,retired;
reg [1:0] selected;
reg [WIDTH-1:0] sample;
wire ready,grant,probe;
wire [2:0] tag;
wire [1:0] arm;
split dut(clk,reset,valid,ctx,ready,grant,tag,arm,probe,done,retired,selected,sample);
integer f,i,r,rd,g,t,a,p;
initial begin
    f=$fopen("vectors","r");
    for(i=0;i<CYCLES;i=i+1) begin
        r=$fscanf(f,"%d %d %d %d %d %d %d %d %d %d %d %d",reset,valid,ctx,done,retired,selected,sample,rd,g,t,a,p);
        #1;
        if(r!=12 || (!reset && (ready!==rd[0] || grant!==g[0] ||
          (grant && (tag!==t[2:0] || arm!==a[1:0] || probe!==p[0]))))) $fatal(1,"cycle %d",i);
        #1 clk=1; #1 clk=0;
    end
end
endmodule
"""


def vectors(path,bits):
    rng=random.Random(407)
    data=groups()
    lines=[]
    stalls=grants=reorders=0
    for part in (0,1,2):
        states=[State() for _ in range(6)]
        lines.append([1]+[0]*11)
        jobs=(list(replay(data,part,bits,max(0,18-bits))) if part<2 else
              [(rng.randrange(6),None,None,rng.choice([0,(1<<bits)-1,rng.randrange(1<<bits)]),0,0)
               for _ in range(1200)])
        busy={}
        pipe={}
        t=j=0
        while j<len(jobs) or busy:
            valid=int(j<len(jobs))
            ctx=jobs[j][0] if valid else 0
            ready=int(ctx not in busy)
            stalls+=valid*(1-ready)
            grant=int(t in pipe)
            tag,a,p=pipe.pop(t,(0,0,0))
            grants+=grant
            due=[k for k,v in busy.items() if v[0]<=t]
            retired=selected=sample=0
            if valid and ready:
                _,arm,probe,value,_,_=jobs[j]
                choice=states[ctx].decision()
                if part<2:
                    assert choice==(arm,probe)
                pipe[t+2]=(ctx,*choice)
                busy[ctx]=(t+rng.randrange(3,14),choice[0],value,j)
                j+=1
            if due:
                retired=rng.choice(due)
                reorders+=int(busy[retired][3]!=min(x[3] for x in busy.values()))
                _,selected,sample,_=busy.pop(retired)
                states[retired].push(sample)
            lines.append([0,valid,ctx,int(bool(due)),retired,selected,sample,ready,grant,tag,a,p])
            t+=1
        assert not pipe
    (path/'vectors').write_text(''.join(' '.join(map(str,line))+'\n' for line in lines))
    return [bits,len(lines),grants,stalls,reorders]


if __name__=='__main__':
    result='method,seed,cells,ram,mhz,bits,cycles,grants,stalls,reorders\n'
    for bits in (20,14,8):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            fields=vectors(path,bits)
            src=(ROOT/'split.v').read_text().replace('W=20',f'W={bits}')
            simulate(path,src,TB.replace('WIDTH',str(bits)).replace('CYCLES',str(fields[1])))
            route(path,path,str(bits),'split',fields)
            result+=(path/f'rows_{bits}.csv').read_text()
            (ROOT/'raw.csv').write_text(result)
