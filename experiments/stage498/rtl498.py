"""Replay tagged memory delays against real integer projection operands."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (492,497):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from ends492 import dispatcher, fold
from integrated490 import T, Decoder, build, corpus, operands, frozen, pack, fields, simulate
from model497 import model, PROFILES, DEPTHS, JOBS


def design(codes,d):
    assert d in DEPTHS
    return dispatcher('revise')+fold(codes,4)+(ROOT.parent/'stage497/window.v').read_text().replace('D=4,',f'D={d},')


TB = """module tb;
reg clk=0,reset=1;
reg [8:0] a=0,b=0;
wire [1:0] req={b<32,a<32};
wire [1:0] grant;
reg [1:0] accepted;
wire request,result;
reg accept,response;
wire [11:0] address;
wire [WIDTH-1:0] ticket;
reg [3:0] returned,slot;
wire [9:0] tag;
wire [59:0] sums;
reg [31:0] mem[0:4095];
reg [59:0] answers[0:1023];
reg [46:0] events[0:TICKS-1];
reg want,pop,fire;
reg [11:0] addr,source;
reg [9:0] expected;
windowed dut(clk,reset,req,{1'b0,a},{1'b1,b},grant,request,accept,address,ticket,
             response,returned[WIDTH-1:0],mem[source],result,tag,sums);
integer i,done=0;
initial begin
    $readmemh("words.hex",mem);
    $readmemh("sums.hex",answers);
    $readmemh("events.hex",events);
    #1 clk=1; #1 clk=0; reset=0;
    for(i=0;i<TICKS;i=i+1) begin
        {want,accept,addr,slot,response,returned,source,pop,fire,expected}=events[i];
        #1;
        if(request!==want || dut.pop!==pop) $fatal(1,"control %d",i);
        if(request && (address!==addr || ticket!==slot)) $fatal(1,"read %d",i);
        accepted=grant;
        clk=1; #1 clk=0;
        a=a+accepted[0]; b=b+accepted[1];
        if(result!==fire) $fatal(1,"result %d",i);
        if(result) begin
            if(tag!==expected || sums!==answers[expected]) $fatal(1,"arithmetic %d",i);
            done=done+1;
        end
    end
    if(done!=64 || a!=32 || b!=32) $fatal(1,"incomplete");
end
endmodule
"""


def events(trace):
    for request,accept,addr,slot,response,returned,src,pop,job in trace:
        yield (int(request)<<46 | int(accept)<<45 | addr<<33 | slot<<29 |
               int(response)<<28 | returned<<24 | src<<12 | int(pop)<<11 |
               int(job>=0)<<10 | max(job,0))


def memory(path,dec,order,test):
    words = np.zeros(4096,dtype=int)
    sums = np.zeros(1024,dtype=int)
    for flow,block in enumerate((1,3)):
        data = operands(dec,test,block,1)
        words[2048*flow:2048*flow+128] = pack(fields(data,order))[:128]
        sums[512*flow:512*flow+32] = ((data[2].reshape(-1,4)[:32]&32767)<<(15*np.arange(4))).sum(1)
    np.savetxt(path/'words.hex',words,fmt='%08x')
    np.savetxt(path/'sums.hex',sums,fmt='%015x')


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head profile seed depth cycles jobs'.split())
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            memory(path,dec,order,test)
            for d in DEPTHS:
                for profile in PROFILES:
                    trace,stats = model(d,profile,41)
                    np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
                    tb = TB.replace('TICKS',str(len(trace))).replace('WIDTH',str(max(1,(d-1).bit_length())))
                    simulate(path,design(codes,d),tb)
                    out.writerow([head,profile,41,d,stats[0],JOBS])
                    f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
