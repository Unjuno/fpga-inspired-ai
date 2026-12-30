"""Stress the revised and timed schedulers against the compacting baseline."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage494'))
from next494 import timed
from integrated490 import T, Decoder, build, corpus, operands, frozen, joined, simulate

TB = """module tb;
reg clk=0,reset;
reg [1:0] req,offer,accepted;
reg [2:0] trace[0:11999];
reg [8:0] a=0,b=0;
wire [9:0] id0={1'b0,a},id1={1'b1,b};
wire [1:0] g0,g1,g2;
wire [11:0] x0,x1,x2;
wire [9:0] t0,t1,t2;
wire [59:0] s0,s1,s2;
wire v0,v1,v2;
wire [31:0] data={x0,x0,x0[7:0]};
base d0(clk,reset,req,id0,id1,g0,data,x0,v0,t0,s0);
rev d1(clk,reset,req,id0,id1,g1,data,x1,v1,t1,s1);
timer d2(clk,reset,req,id0,id1,g2,data,x2,v2,t2,s2);
integer i,fd,flush=0,issued=0,exchanges=0,done=0;
initial begin
    $readmemh("stress.hex",trace);
    req=0;
    for(i=0;i<12000;i=i+1) begin
        {reset,offer}=trace[i];
        req=reset ? 0 : req|offer;
        #1;
        if(!reset) begin
            if({g0,d0.issue,x0}!=={g1,d1.issue,x1} ||
               {g0,d0.issue,x0}!=={g2,d2.issue,x2}) $fatal(1,"control %d",i);
            if(d2.service!==(d2.ready && d2.beat==0)) $fatal(1,"timer %d",i);
            issued=issued+d0.issue;
            if(d0.issue && |g0 && d0.queue.total==8) exchanges=exchanges+1;
        end else flush=flush+1;
        accepted=g0; clk=1; #1;
        if(reset) begin a=0; b=0; end
        else begin a=a+accepted[0]; b=b+accepted[1]; req=req & ~accepted; end
        if({v0,t0,s0}!=={v1,t1,s1} || {v0,t0,s0}!=={v2,t2,s2}) $fatal(1,"outputs %d",i);
        done=done+v0;
        clk=0;
    end
    fd=$fopen("counts","w"); $fdisplay(fd,"%d %d %d %d",flush,issued,exchanges,done); $fclose(fd);
end
endmodule
"""


def rename(src,name):
    for module in ('dispatch','head','dot','joined'):
        new = name if module=='joined' else name+'_'+module
        src = src.replace('module '+module+'(', 'module '+new+'(')
        src = src.replace('module '+module+' #','module '+new+' #')
        src = src.replace('\n'+module+' ','\n'+new+' ')
    return src


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head cycles resets issued exchanges done'.split())
        for h in (116,117,118):
            _,codes = frozen(h,operands(Decoder(api,h),train,4))
            src = (rename(joined(codes,1,'rr'),'base') + rename(timed(codes,1,'revise'),'rev')
                   + rename(timed(codes,1,'timer'),'timer'))
            rng = np.random.default_rng(h)
            rates = np.repeat([0.01,0.2,0.04,0.8],3000)
            trace = sum((rng.random(len(rates))<rates).astype(int)<<i for i in (0,1))
            trace |= (rng.random(len(rates))<0.006).astype(int)<<2
            trace[0] = 4
            np.savetxt(path/'stress.hex',trace,fmt='%x')
            simulate(path,src,TB)
            out.writerow([h,len(trace),*(path/'counts').read_text().split()])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
