"""Fuse eight signed comparisons per beat into the packed tag selector."""
from pathlib import Path
import csv
import random
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from projection import simulate,route

MODES = [f'{w}_{k}' for w in (16,32,96) for k in ('zero','median')]


def pack(row):
    return sum((v&255)<<(8*i) for i,v in enumerate(row))


def design(limits):
    src = (ROOT.parent/'stage289/rotate.v').read_text().replace('parameter W=32',f'parameter W={len(limits)}')
    cases = '\n'.join(f"    {i//8}: limit = 64'h{pack(limits[i:i+8]):016x};" for i in range(0,len(limits),8))
    return src+f"""
module top(input clk,valid,insert,first,last,input [3:0] addr,input [63:0] data,
           output done,output [1:0] age,output [6:0] distance);
reg [63:0] limit;
always @* begin
  case(addr)
{cases}
    default: limit=0;
  endcase
end
wire [7:0] bits;
genvar i;
generate for(i=0;i<8;i=i+1) begin: threshold
  assign bits[i] = $signed(data[i*8+:8]) >= $signed(limit[i*8+:8]);
end endgenerate
nearest selector(clk,valid,insert,first,last,bits,done,age,distance);
endmodule
"""


def main(mode):
    w,kind = mode.split('_')
    w = int(w)
    with (ROOT.parent/'stage291/medians.csv').open() as f:
        levels = [int(r['threshold']) for r in csv.DictReader(f)][::96//w]
    limits = levels if kind=='median' else [0]*w
    verify(ROOT,mode,limits,design(limits))


def verify(root,mode,limits,src,order=None,router=route,extra_cycles=0):
    w = len(limits)
    rng = random.Random(292)
    words,expected,flags,answers = [],[],[],[]
    stored = []
    for t in range(512):
        if t%64==0:
            stored = []
        row = [t-128]*w if t<256 else [rng.randrange(-128,128) for _ in range(w)]
        ordered = row if order is None else [row[i] for i in order]
        tag = [int(x>=cut) for x,cut in zip(ordered,limits)]
        if t%64==0 or t%5==0:
            stored = [tag]+stored[:3]
            flags.append(3 if t%64==0 else 1)
            answers.append(0)
        else:
            flags.append(0)
            answers.append(min(4*sum(a!=b for a,b in zip(tag,s))+age for age,s in enumerate(stored)))
        for i in range(0,w,8):
            words.append(pack(row[i:i+8]))
            expected.append(sum(b<<j for j,b in enumerate(tag[i:i+8])))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name,data in [('words',words),('expected',expected),('flags',flags),('answers',answers)]:
            (path/name).write_text(''.join(f'{x:x}\n' for x in data))
        tb = f"""module tb;
reg clk=0,valid=0,ins=0,first=0,last=0;
reg [3:0] addr;
reg [63:0] x,words[0:{len(words)-1}];
reg [7:0] expected[0:{len(words)-1}];
reg [1:0] flags[0:511];
reg [8:0] answers[0:511];
wire done; wire [1:0] age; wire [6:0] distance;
integer i,j,p;
top dut(clk,valid,ins,first,last,addr,x,done,age,distance);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("words",words); $readmemh("expected",expected);
  $readmemh("answers",answers); $readmemh("flags",flags);
  repeat({2+extra_cycles}) tick;
  for(i=0;i<512;i=i+1) begin
    {{first,ins}}=flags[i];
    for(j=0;j<{w//8};j=j+1) begin
      valid=1; addr=j; last=j=={w//8-1}; p=i*{w//8}+j; x=words[p]; tick;
      if(done!==0 || dut.bits!==expected[p]) $fatal(1,"beat %d",p);
    end
    valid=0;
    repeat({extra_cycles}) begin tick; if(done!==0) $fatal(1,"early result %d",i); end
    tick;
    if(done!==1 || (!ins && {{distance,age}}!==answers[i])) $fatal(1,"query %d",i);
  end
end endmodule"""
        simulate(path,src,tb)
        router(path,root,mode,'top',[len(expected),flags.count(0),w//8+1+extra_cycles])


if __name__=='__main__':
    if len(sys.argv)>1:
        main(sys.argv[1])
    else:
        parts = [(ROOT/f'rows_{m}.csv').read_text() for m in MODES]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,beats,queries,cycles\n'+''.join(parts))
