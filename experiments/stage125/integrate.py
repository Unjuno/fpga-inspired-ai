"""Route a registered signed rounding and saturation stage with a top-two bank."""
import csv
import random
import sys
import tempfile
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage120'))
from selector import rtl,place

MODES = {'fixed16':[16],'fixed18':[18],'dual':[16,18],'variable':list(range(1,23))}


def design(mode):
    shift = {'fixed16':'16','fixed18':'18','dual':"(control[1] ? 18 : 16)",
             'variable':'control'}[mode]
    return rtl(12,2,0).replace('module top','module bank') + f"""
module top(input clk,reset,valid,input signed [33:0] product,
input [4:0] shift,input [10:0] id,output [47:0] result);
reg signed [33:0] x;
reg [4:0] control;
reg [10:0] row;
reg en;
always @(posedge clk) begin
  x <= reset ? 0 : product;
  control <= reset ? 16 : shift;
  row <= reset ? 0 : id;
  en <= valid && !reset;
end
wire signed [33:0] temp = x >>> ({shift}-1);
wire signed [33:0] rounded = (temp >>> 1) + $signed({{1'b0,temp[0]}});
wire [11:0] score = rounded > 2047 ? 12'h7ff :
                    rounded < -2048 ? 12'h800 : rounded[11:0];
bank core(clk,reset,en,score,row,result);
endmodule
"""


def verify(path,mode):
    rng = random.Random(125)
    tb = ["""module tb;
reg clk=0,reset=0,valid=0;
reg [33:0] product;
reg [4:0] shift;
reg [10:0] id;
wire [47:0] result;
top dut(clk,reset,valid,product,shift,id,result);
initial begin"""]
    count = 0
    for r in MODES[mode]:
        edge = [((2*k+1)<<(r-1))+delta for k in (-2049,-2048,-1,0,2046,2047)
                for delta in (-1,0,1)]
        edge += [-(1<<33),(1<<33)-1]
        edge = [x for x in edge if -(1<<33)<=x<(1<<33)]
        # Single valid row makes even negative saturation visible.
        streams = [[x] for x in edge] + [[rng.randrange(-(1<<33),1<<33) for _ in range(128)] for _ in range(4)]
        for seq in streams:
            tb.append(f'reset=1; shift={r}; #1 clk=1; #1 clk=0; reset=0;')
            keys = []
            for x,i in zip(seq,rng.sample(range(2048),len(seq))):
                tb.append(f"valid=1; product=34'h{x%(1<<34):x}; id={i}; #1 clk=1; #1 clk=0;")
                s = max(-2048,min(2047,(x+(1<<(r-1)))>>r))
                keys.append((1<<23)|((s+2048)<<11)|(2047-i))
            expected = sum(k<<(24*j) for j,k in enumerate(sorted(keys,reverse=True)[:2]))
            mask = (1<<(24*min(len(keys),2)))-1
            tb.append('valid=0; repeat(2) begin #1 clk=1; #1 clk=0; end')
            tb.append(f"""if ((result & 48'h{mask:x}) !== 48'h{expected:x}) $fatal(1,"case {count}");""")
            count += 1
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)
    return count


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode cases seed cells MHz'.split())
        for mode in MODES:
            (path/'design.v').write_text(design(mode))
            cases = verify(path,mode)
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for seed in (1,2,3):
                out.writerow([mode,cases,seed,*place(path,seed)])
                f.flush()


if __name__=='__main__':
    main()
