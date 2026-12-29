"""Compare a fused and a registered anchor subtraction before bank selection."""
from pathlib import Path
import csv
import random
import sys
import tempfile
import subprocess
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage120'))
from selector import rtl,place


def design(bits,pipe):
    n = bits+12
    mid = """
reg signed [18:0] q;
reg [10:0] j;
reg v;
always @(posedge clk) begin
  q <= reset ? 0 : rounded;
  j <= reset ? 0 : row;
  v <= en && !reset;
end
""" if pipe else """
wire signed [18:0] q = rounded;
wire [10:0] j = row;
wire v = en;
"""
    limit = 1<<(bits-1)
    return rtl(bits,2,0).replace('module top','module bank') + f"""
module top(input clk,reset,valid,input signed [33:0] product,
input signed [18:0] anchor,input [10:0] id,output [{2*n-1}:0] result);
reg signed [33:0] x;
reg signed [18:0] base;
reg [10:0] row;
reg en;
always @(posedge clk) begin
  x <= reset ? 0 : product;
  if (reset) base <= anchor;
  row <= reset ? 0 : id;
  en <= valid && !reset;
end
wire signed [18:0] rounded = (x >>> 16) + $signed({{1'b0,x[15]}});
{mid}
wire signed [19:0] diff = q - base;
wire [{bits-1}:0] score = diff < -{limit} ? {limit} :
                          diff >= {limit} ? {limit-1} : diff[{bits-1}:0];
bank core(clk,reset,v,score,j,result);
endmodule
"""


def verify(path,bits,pipe):
    rng = random.Random(130)
    n = bits+12
    limit = 1<<(bits-1)
    tb = [f"""module tb;
reg clk=0,reset=0,valid=0;
reg [33:0] product;
reg [18:0] anchor;
reg [10:0] id;
wire [{2*n-1}:0] result;
top dut(clk,reset,valid,product,anchor,id,result);
initial begin"""]
    for case in range(64):
        a = rng.randrange(-100000,100001)
        seq = [(a+rng.randrange(-limit,limit))*65536+rng.randrange(-32768,32768)
               for _ in range(128)]
        if case<12:
            seq = [(a+(-limit-1,-limit,-1,0,limit-1,limit)[case//2])*65536+(32767+case%2)]*2
        if case in (12,13):
            a = (-131072,131072)[case-12]
            seq = [-(1<<33),(1<<33)-1]
        tb.append(f"anchor=19'h{a%(1<<19):x}; reset=1; #1 clk=1; #1 clk=0; reset=0;")
        keys = []
        for x,i in zip(seq,rng.sample(range(2048),len(seq))):
            tb.append(f"valid=1; product=34'h{x%(1<<34):x}; id={i}; #1 clk=1; #1 clk=0;")
            s = min(2*limit-1,max(0,((x+32768)>>16)-a+limit))
            keys.append((1<<(n-1))|(s<<11)|(2047-i))
        hi,lo = sorted(keys,reverse=True)[:2]
        tb.append(f'valid=0; repeat({2+pipe}) begin #1 clk=1; #1 clk=0; end')
        tb.append(f"""if (result !== {2*n}'h{hi+(lo<<n):x}) $fatal(1,"case {case}");""")
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits pipe seed cells MHz'.split())
        for bits in (9,10,11):
            for pipe in (0,1):
                (path/'design.v').write_text(design(bits,pipe))
                verify(path,bits,pipe)
                script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
                subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                for seed in (1,2,3):
                    out.writerow([bits,pipe,seed,*place(path,seed)])
                    f.flush()


if __name__=='__main__':
    main()
