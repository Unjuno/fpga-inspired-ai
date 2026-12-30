"""Prove combinational ranking for all valid distances and FIFO occupancies."""
from pathlib import Path
import csv
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage336'))
from tree336 import MODES as TREES,tree,design
from rank334 import MODES as NETWORKS


def miter(mode):
    source = (tree if mode in TREES else design)(mode,[0]*32)
    # Retain the generated rank assignments and expression used at retirement.
    assign = source[source.index('  assign rank_key'):source.index('always @(posedge clk) begin\n  finish')]
    assign = assign.replace('end endgenerate','end endgenerate\n')
    expression = source.split('if(finish) {distance,age} <= ')[1].split(';')[0]
    width = 7 if mode=='base' else 6
    return f"""module check(input [23:0] data,input [1:0] count_minus_one,output bad);
wire [3:0] occupied = 4'b1111 >> (3-count_minus_one);
wire [{width+1}:0] rank_key[0:3];
genvar i;
generate for(i=0;i<4;i=i+1) begin: lane
  wire [{width-1}:0] sum = data[6*i+:6];
{assign}
wire [8:0] got = {expression};
integer j;
reg [8:0] expected;
reg legal;
always @* begin
  expected = 511;
  legal = 1;
  for(j=0;j<4;j=j+1) begin
    if(data[6*j+:6]>32) legal=0;
    if(j<=count_minus_one && data[6*j+:6]<expected[8:2])
      expected = {{1'b0,data[6*j+:6],j[1:0]}};
  end
end
assign bad = legal && (got!=expected);
endmodule
"""


def main():
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for mode in NETWORKS+TREES:
            (Path(tmp)/'check.v').write_text(miter(mode))
            script = 'read_verilog -sv check.v; prep -top check -flatten; sat -verify -prove bad 0'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=tmp,check=True)
            rows.append([mode,4,33**4,4*33**4,1])
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','occupancies','tuples','domain','proved'])
        out.writerows(rows)


if __name__=='__main__':
    main()
