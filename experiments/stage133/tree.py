"""Fixed-size fully parallel signed mean trees."""
from pathlib import Path
import csv
import random
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage59'))
from route import place


def design(n):
    shift = n.bit_length()-1
    terms = [f'$signed(x[{i*19} +: 19])' for i in range(n)]
    while len(terms)>1:
        terms = [f'({a}+{b})' for a,b in zip(terms[::2],terms[1::2])]
    return f"""module top(input clk,input [{19*n-1}:0] data,output reg signed [18:0] anchor);
reg [{19*n-1}:0] x;
wire signed [{18+shift}:0] total = {terms[0]};
always @(posedge clk) begin
  x <= data;
  anchor <= total >>> {shift};
end
endmodule
"""


def verify(path,n):
    rng = random.Random(133)
    rows = [[v]*n for v in (-262144,-1,0,1,262143)]
    rows += [[rng.randrange(-262144,262144) for _ in range(n)] for _ in range(128)]
    tb = [f"""module tb;
reg clk=0;
reg [{19*n-1}:0] data;
wire [18:0] anchor;
top dut(clk,data,anchor);
initial begin"""]
    for i,row in enumerate(rows+[rows[0]]):
        val = sum((x%524288)<<(19*k) for k,x in enumerate(row))
        tb.append(f"data={19*n}'h{val:x}; #1 clk=1; #1 clk=0;")
        if i:
            expected = (sum(rows[i-1])//n)%524288
            tb.append(f"""if (anchor !== 19'h{expected:x}) $fatal(1,"case {i}");""")
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('count seed cells MHz'.split())
        for n in (2,4,8):
            (path/'design.v').write_text(design(n))
            verify(path,n)
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for seed in (1,2,3):
                out.writerow([n,seed,*place(path,seed)])
                f.flush()


if __name__=='__main__':
    main()
