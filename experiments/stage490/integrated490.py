"""Issue tagged four-beat jobs from both producers to the one-multiplier head."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (477,488):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from fold477 import T, Decoder, build, corpus, operands, frozen, pack, fields, fold, simulate
from replay488 import design, trial, PATTERNS

TB = """module tb;
reg clk=0,reset=1;
reg [1:0] req,want;
reg [9:0] id0,id1,expected;
reg [31:0] memory[0:4095];
reg [59:0] answers[0:1023];
reg [34:0] events[0:TICKS-1];
wire [11:0] address;
wire result;
wire [59:0] sums;
wire [1:0] grant;
wire [9:0] tag;
reg fire;
joined dut(clk,reset,req,id0,id1,grant,memory[address],address,result,tag,sums);
integer i,done=0;
initial begin
    $readmemh("memory.hex",memory);
    $readmemh("answers.hex",answers);
    $readmemh("events.hex",events);
    #1 clk=1; #1 clk=0; reset=0;
    for(i=0;i<TICKS;i=i+1) begin
        {req,id0,id1,want,fire,expected}=events[i];
        #1;
        if(grant!==want) $fatal(1,"grant %d",i);
        clk=1; #1 clk=0;
        if(result!==fire) $fatal(1,"result %d",i);
        if(result) begin
            if(tag!==expected || sums!==answers[expected]) $fatal(1,"tag or arithmetic %d",i);
            done=done+1;
        end
    end
    if(done!=384) $fatal(1,"drain");
end
endmodule
"""


def joined(codes,r,m):
    return design(r,m)+fold(codes,4)+(ROOT/'join.v').read_text()


def events(pattern,seed,r,m):
    trace = []
    stats = list(trial(pattern,seed,r,m,trace))
    words = [0]*stats[0][6]
    for t,(req,a,b,service,grant,issue,job) in enumerate(trace):
        words[t] |= req<<33 | a<<23 | b<<13 | grant<<11
        if issue:
            words[t+20] |= 1<<10 | job
    return words


@T.inference_mode()
def main(path,root=ROOT,builder=joined,policies=None):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    api = build(path)
    with (root/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head pattern reserve mode cycles jobs'.split())
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            memory = []
            answers = []
            for block in (1,3):
                data = operands(dec,test,block,6)
                memory.extend(pack(fields(data,order))[:2048])
                answers.extend(((data[2].reshape(-1,4)[:512]&32767)<<(15*np.arange(4))).sum(1))
            np.savetxt(path/'memory.hex',memory,fmt='%08x')
            np.savetxt(path/'answers.hex',answers,fmt='%015x')
            for r,m in policies or [(4,'rr'),(0,'rr'),(1,'rr'),(1,'long'),(1,'cap3'),(1,'old')]:
                for pattern in PATTERNS:
                    words = events(pattern,11,r,m if policies is None or m=='lock' else 'rr')
                    np.savetxt(path/'events.hex',words,fmt='%09x')
                    simulate(path,builder(codes,r,m),TB.replace('TICKS',str(len(words))))
                    out.writerow([head,pattern,r,m,len(words),384])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
