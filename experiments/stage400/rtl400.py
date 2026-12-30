"""Compare stallable cap reduction to Python and route the selector alone."""
import csv
from pathlib import Path
import random
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from projection import simulate,route

TB="""module tb;
reg clk=0, reset=1, valid, stop, accept;
reg [5:0] cap;
reg [11:0] actions;
wire ready,pending;
wire [1:0] bucket;
wire [2:0] action;
selector dut(clk,reset,valid,ready,cap,stop,actions,pending,accept,bucket,action);
integer f,i,r,rd,pend,b,a;
initial begin
    #1 clk=1; #1 clk=0; reset=0;
    f=$fopen("inputs","r");
    for(i=0;i<CYCLES;i=i+1) begin
        r=$fscanf(f,"%d %d %d %d %d %d %d %d %d",valid,cap,stop,actions,accept,rd,pend,b,a);
        #1;
        if(r!=9 || ready!==rd[0] || pending!==pend[0] ||
           (pending && (bucket!==b[1:0] || action!==a[2:0]))) $fatal(1,"cycle %d",i);
        #1 clk=1; #1 clk=0;
    end
end
endmodule
"""


def vectors(path):
    rng=random.Random(400)
    with (ROOT.parent/'stage399'/'raw.csv').open() as f:
        table=next(csv.DictReader(f))
    ids=['bulk','q2','s2','q4','s4']
    default=sum(ids.index(table[b])<<(3*i) for i,b in enumerate(('stop','light','wide','heavy')))
    counts=[0]*4
    pending=cycles=stalls=b=a=0
    with (path/'inputs').open('w') as f:
        def beat(valid,cap,stop,actions,accept):
            nonlocal pending,cycles,stalls
            ready=int(not pending or accept)
            print(valid,cap,stop,actions,accept,ready,pending,b,a,file=f)
            cycles+=1
            stalls+=1-ready
            if accept:
                pending=0
            return ready and valid
        for i in range(512):
            caps=([8]*64,[8]*63+[9],[16]*63+[27],[16]*63+[28],[32]*64,
                  [1]*64,[rng.randint(1,32) for _ in range(64)])[i%7]
            stop=int(i%5==0)
            actions=default if i%2 else rng.randrange(4096)
            for cap in caps:
                valid=0
                while True:
                    valid=valid or int(rng.random()<0.8)
                    if beat(valid,cap,stop,actions,int(rng.random()<0.4)):
                        break
            b=0 if stop else 1 if sum(caps)<=512 else 2 if max(caps)-min(caps)>=12 else 3
            counts[b]+=1
            a=(actions>>(3*b))&7
            pending=1
        beat(0,1,0,0,1)
        beat(0,1,0,0,1)
    return [cycles,stalls,*counts]


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        fields=vectors(path)
        simulate(path,(ROOT/'selector.v').read_text(),TB.replace('CYCLES',str(fields[0])))
        route(path,path,'selector','selector',fields)
        (ROOT/'raw.csv').write_text('method,seed,cells,ram,mhz,cycles,stalls,stop,light,wide,heavy\n'+
                                    (path/'rows_selector.csv').read_text())
