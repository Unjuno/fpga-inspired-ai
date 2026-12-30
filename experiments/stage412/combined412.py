"""Join the streamed window to the 14-bit controller with real trace samples."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage410'))
from window410 import source,simulate,route,reference,workloads

TB="""module tb;
reg clk=0,reset,push,done;
reg [9:0] item;
reg [2:0] retired;
reg [1:0] selected;
reg [13:0] sample;
wire ready,grant,probe;
wire [2:0] tag;
wire [1:0] arm;
wire [6:0] id;
combined dut(clk,reset,push,item,ready,done,retired,selected,sample,grant,tag,arm,probe,id);
integer f,i,r,rd,g,t,a,p,j;
initial begin
    f=$fopen("vectors","r");
    for(i=0;i<CYCLES;i=i+1) begin
        r=$fscanf(f,"%d %d %d %d %d %d %d %d %d %d %d %d %d",
                  reset,push,item,done,retired,selected,sample,rd,g,t,a,p,j);
        #1;
        if(r!=13 || (!reset && (ready!==rd[0] || grant!==g[0] ||
           (dut.issue && dut.can_issue!==1'b1) ||
           (grant && (tag!==t[2:0] || arm!==a[1:0] || probe!==p[0] || id!==j[6:0])))))
           $fatal(1,"cycle %d",i);
        #1 clk=1; #1 clk=0;
    end
end
endmodule
"""


def vectors(path,d,schedule=reference):
    cycles=grants=0
    with (path/'vectors').open('w') as f:
        for _,jobs in workloads():
            lines,_=schedule(jobs,d)
            print(1,*([0]*12),file=f)
            cycles+=len(lines)+1
            for t,(push,item,done,ready,_) in enumerate(lines):
                retired,selected,_,sample,_=jobs[done] if done is not None else [0]*5
                j=lines[t-2][-1] if t>=2 else None
                tag,arm,probe,_,_=jobs[j] if j is not None else [0]*5
                grants+=int(j is not None)
                print(0,push,item,int(done is not None),retired,selected,sample,ready,
                      int(j is not None),tag,arm,probe,j or 0,file=f)
    assert grants==64*96
    return [cycles,grants]


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('depth,seed,cells,ram,mhz,cycles,grants\n')
        for d in (1,8,16):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                src=source(d)+(ROOT.parent/'stage407'/'split.v').read_text()+(ROOT/'combined.v').read_text()
                fields=vectors(path,d)
                simulate(path,src,TB.replace('CYCLES',str(fields[0])))
                route(path,path,str(d),'combined',fields)
                f.write((path/f'rows_{d}.csv').read_text())
                f.flush()
