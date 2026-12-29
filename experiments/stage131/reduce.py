"""Time-multiplex a signed 16-score mean across a variable number of lanes."""
from pathlib import Path
import random
import csv
import sys
import subprocess
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage59'))
from route import place


def design(lanes):
    terms = [f'$signed(x[{19*i} +: 19])' for i in range(lanes)]
    while len(terms)>1:
        terms = [f'({a}+{b})' for a,b in zip(terms[::2],terms[1::2])]
    return f"""module top(input clk,first,valid,input [{19*lanes-1}:0] data,
output signed [18:0] anchor);
reg [{19*lanes-1}:0] x;
reg start,en;
reg signed [22:0] accum;
wire signed [22:0] partial = {terms[0]};
always @(posedge clk) begin
  x <= data;
  start <= first;
  en <= valid;
  if (en) accum <= start ? partial : accum + partial;
end
assign anchor = accum[22:4];
endmodule
"""


def verify(path,lanes):
    rng = random.Random(131)
    tb = [f"""module tb;
reg clk=0,first=0,valid=0;
reg [{19*lanes-1}:0] data;
wire [18:0] anchor;
top dut(clk,first,valid,data,anchor);
initial begin"""]
    rows = [[x]*16 for x in (-262144,262143,-1,0,1)]
    rows += [[rng.randrange(-262144,262144) for _ in range(16)] for _ in range(128)]
    for i,row in enumerate(rows):
        for j in range(0,16,lanes):
            if rng.random()<0.2:
                tb.append('valid=0; #1 clk=1; #1 clk=0;')
            val = sum((x%524288)<<(19*k) for k,x in enumerate(row[j:j+lanes]))
            tb.append(f"valid=1; first={int(j==0)}; data={19*lanes}'h{val:x}; #1 clk=1; #1 clk=0;")
        tb.append('valid=0; #1 clk=1; #1 clk=0;')
        tb.append(f"""if (anchor !== 19'h{(sum(row)//16)%524288:x}) $fatal(1,"case {i}");""")
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('lanes cycles seed cells MHz'.split())
        for lanes in (1,2,4,8):
            (path/'design.v').write_text(design(lanes))
            verify(path,lanes)
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for seed in (1,2,3):
                out.writerow([lanes,16//lanes+1,seed,*place(path,seed)])
                f.flush()


if __name__=='__main__':
    main()
