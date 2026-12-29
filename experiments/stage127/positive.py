"""Measure positive-only score saturation and top-two selection."""
from pathlib import Path
import csv
import random
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage120'))
from selector import rtl,place


def design(bits,r):
    n = bits+12
    # Bias unsigned values into the signed selector's range by toggling its MSB.
    return rtl(bits,2,0).replace('module top','module bank') + f"""
module top(input clk,reset,valid,input signed [33:0] product,
input [10:0] id,output [{2*n-1}:0] result);
reg signed [33:0] x;
reg [10:0] row;
reg en;
always @(posedge clk) begin
  x <= reset ? 0 : product;
  row <= reset ? 0 : id;
  en <= valid && !reset;
end
wire signed [33:0] rounded = (x >>> {r}) + $signed({{1'b0,x[{r-1}]}});
wire [{bits-1}:0] clipped = x[33] ? 0 :
    rounded > {(1<<bits)-1} ? {(1<<bits)-1} : rounded[{bits-1}:0];
wire [{bits-1}:0] score = clipped ^ {1<<(bits-1)};
bank core(clk,reset,en,score,row,result);
endmodule
"""


def verify(path,bits,r):
    rng = random.Random(127)
    n = bits+12
    tb = [f"""module tb;
reg clk=0,reset=0,valid=0;
reg [33:0] product;
reg [10:0] id;
wire [{2*n-1}:0] result;
top dut(clk,reset,valid,product,id,result);
initial begin"""]
    edge = [((2*k+1)<<(r-1))+delta for k in (-1,0,(1<<bits)-2,(1<<bits)-1)
            for delta in (-1,0,1)] + [-(1<<33),(1<<33)-1]
    streams = [[x,x] for x in edge]
    for scale in (20,26,30,33):
        for _ in range(8):
            streams.append([rng.randrange(-(1<<scale),1<<scale) for _ in range(128)])
    for case,seq in enumerate(streams):
        tb.append('reset=1; #1 clk=1; #1 clk=0; reset=0;')
        keys = []
        for x,i in zip(seq,rng.sample(range(2048),len(seq))):
            tb.append(f"valid=1; product=34'h{x%(1<<34):x}; id={i}; #1 clk=1; #1 clk=0;")
            s = max(0,min((1<<bits)-1,(x+(1<<(r-1)))>>r))
            keys.append((1<<(n-1))|(s<<11)|(2047-i))
        a,b = sorted(keys,reverse=True)[:2]
        tb.append('valid=0; repeat(2) begin #1 clk=1; #1 clk=0; end')
        tb.append(f"""if (result !== {2*n}'h{a+(b<<n):x}) $fatal(1,"case {case}");""")
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits shift seed cells MHz'.split())
        for bits,r in ((10,17),(11,16),(12,15),(12,14),(13,14),(14,13),(16,11)):
            (path/'design.v').write_text(design(bits,r))
            verify(path,bits,r)
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for seed in (1,2,3):
                out.writerow([bits,r,seed,*place(path,seed)])
                f.flush()


if __name__=='__main__':
    main()
