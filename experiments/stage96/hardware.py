"""One signed-gap magnitude to unsigned exponential weight on iCE40."""
import csv
import sys
import tempfile
import json
import subprocess
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
for stage in (76,87,93):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from datapath import check_cells,place
from map_silu import rom
from fixed_exp import lookup,index,T,weights


def rtl(bits,mode,pipeline):
    table = (lookup(6)*(1<<bits)).round().int().numpy()
    bias = "0" if mode=='floor' else "((17'd1 << exponent) >> 1)"
    reg = 'reg' if pipeline else 'wire'
    assign = 'always @(posedge clk) ' if pipeline else 'assign '
    op = '<=' if pipeline else '='
    return f"""module top(input clk, input [11:0] data, output reg [{bits}:0] result);
reg [11:0] gap;
always @(posedge clk) gap <= data;
wire [16:0] product = gap * 17'd23;
wire [16:0] rounded = product + 17'd31 + product[6];
{reg} [10:0] code;
{assign}code {op} rounded[16:6];
{rom('mantissa',table,bits+1,'code[5:0]')}
wire [4:0] exponent = code[10:6];
wire [16:0] biased = mantissa_out + {bias};
always @(posedge clk) result <= biased >> exponent;
endmodule
"""


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits mode pipeline seed cells MHz'.split())
        x = T.arange(4096)
        for bits in (6,10):
            for mode in ('floor','nearest'):
                ref = weights(index(x.float()/256,6,23/16),
                              (lookup(6)*(1<<bits)).round().int(),bits,mode).numpy()
                for pipe in (0,1):
                    (path/'unit.v').write_text(rtl(bits,mode,pipe))
                    script = 'read_verilog unit.v; synth_ice40 -top top -nobram -json net.json'
                    subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                    net = json.loads((path/'net.json').read_text())['modules']['top']
                    check_cells(net,x.numpy(),ref,latency=2+pipe)
                    for seed in (1,2,3):
                        out.writerow([bits,mode,pipe,seed,*place(path,seed)])
                        f.flush()


if __name__=='__main__':
    main()
