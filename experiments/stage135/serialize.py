"""Account for conversion from 16 signed bytes to eight bit planes."""
from pathlib import Path
import sys
import subprocess
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage134'))
from distributed import run,design,vectors


def wrapped(w,group,pipe):
    core = design(w,group,pipe).replace('module top','module core')
    return core+"""
module top(input clk,load,input [127:0] data,output [15:0] result);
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
core dot(clk,first,plane,result);
endmodule
"""


def verify(path,w,pipe):
    tb = ['''module tb;
reg clk=0,load=0;
reg [127:0] data;
wire [15:0] result;
top dut(clk,load,data,result);
initial begin''']
    expected = {}
    cycle = 0
    for row in list(vectors())+[[0]*16]:
        expected[cycle+9+pipe] = sum(x*y for x,y in zip(w,row))
        val = sum((x%256)<<(8*i) for i,x in enumerate(row))
        tb.append(f"data=128'h{val:x};")
        for tick in range(8):
            tb.append(f'load={int(tick==0)}; #1 clk=1; #1 clk=0;')
            if cycle in expected:
                tb.append(f"""if (result !== 16'h{expected[cycle]%65536:x}) $fatal(1,"cycle {cycle}");""")
            cycle += 1
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


if __name__=='__main__':
    run(ROOT,[(g,p) for g in (1,4) for p in (0,1)],wrapped,verify)
