"""Amortize serialization over two outputs of the same projection."""
import csv
import json
import sys
import tempfile
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage135'))
from serialize import wrapped,design,vectors
from distributed import place


def build(rows):
    if len(rows)==1:
        return wrapped(rows[0],4,1)
    cores = [design(w,4,1).replace('module top',f'module dot{i}') for i,w in enumerate(rows)]
    return '\n'.join(cores)+"""
module top(input clk,load,input [127:0] data,output [31:0] result);
reg [127:0] buffer;
reg first;
wire [15:0] plane;
genvar i;
generate for (i=0;i<16;i=i+1) begin
  assign plane[i] = buffer[8*i+7];
end endgenerate
always @(posedge clk) begin
  buffer <= load ? data : buffer << 1;
  first <= load;
end
dot0 low(clk,first,plane,result[15:0]);
dot1 high(clk,first,plane,result[31:16]);
endmodule
"""


def verify(path,rows):
    width = 16*len(rows)
    tb = [f"""module tb;
reg clk=0,load=0;
reg [127:0] data;
wire [{width-1}:0] result;
top dut(clk,load,data,result);
initial begin"""]
    expected = {}
    for j,x in enumerate(list(vectors())+[[0]*16]):
        dots = [sum(a*b for a,b in zip(x,w)) for w in rows]
        expected[8*j+10] = sum((v%65536)<<(16*k) for k,v in enumerate(dots))
        val = sum((v%256)<<(8*k) for k,v in enumerate(x))
        tb.append(f"data=128'h{val:x};")
        for t in range(8):
            tb.append(f'load={int(t==0)}; #1 clk=1; #1 clk=0;')
            cycle = j*8+t
            if cycle in expected:
                tb.append(f"""if (result !== {width}'h{expected[cycle]:x}) $fatal(1,"cycle {cycle}");""")
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    with (ROOT.parent/'stage56/raw.csv').open() as f:
        weights = {r['row']:json.loads(r['weights']) for r in csv.DictReader(f)
                   if r['matrix']=='blocks.0.ff.pack.weight' and r['order']=='original'}
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rows seed cells MHz'.split())
        for label in ('0','1','01'):
            rows = [weights[i] for i in label]
            (path/'design.v').write_text(build(rows))
            verify(path,rows)
            script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for seed in (1,2,3):
                out.writerow([label,seed,*place(path,seed)])
                f.flush()


if __name__=='__main__':
    main()
