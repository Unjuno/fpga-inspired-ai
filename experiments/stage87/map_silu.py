"""Synthesize and exhaustively simulate logic-only iCE40 SiLU circuits."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parent
for stage in (76,86):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from datapath import check_cells,place
from silu import samples,table,CODES

HEADER = """module top(input clk, input [11:0] data, output reg [16:0] result);
reg [11:0] x;
always @(posedge clk) x <= data;
wire [11:0] mag = x[11] ? -x : x;
wire [16:0] base = x[11] ? 0 : {x,5'b0};
"""


def rom(name,values,bits,address):
    init = '\n'.join(f'  {name}[{i}] = {bits}\'d{int(v)%(1<<bits)};' for i,v in enumerate(values))
    return f"""reg [{bits-1}:0] {name} [0:{len(values)-1}];
initial begin
{init}
end
wire [{bits-1}:0] {name}_out = {name}[{address}];
"""


def rtl(mode,n):
    lines = [HEADER]
    if mode=='fold':
        mag = np.arange(2049)/128
        y = np.rint(4096*mag/(1+np.exp(mag)))
        lines += [rom('residue',y[:2048],11,'mag[10:0]'),
                  "wire [10:0] corr = mag[11] ? 0 : residue_out;"]
        assert y[2048]==0
    elif mode=='relu':
        lines += ["wire [10:0] corr = 0;"]
    else:
        y = samples(n)
        k = (1024//n).bit_length()-1
        if mode=='nearest':
            lines += [f'wire [10:0] idx = (mag[9:0] + 11\'d{1<<(k-1)}) >> {k};',
                      rom('points',y,11,'idx'), 'wire [10:0] interp = points_out;']
        elif mode=='linear':
            address = f'mag[9:{k}]'
            lines += [rom('points',y[:-1],11,address),rom('slopes',np.diff(y),12,address),
                      f"""wire signed [11:0] slope = slopes_out;
wire signed [{k}:0] frac = {{1'b0,mag[{k-1}:0]}};
wire signed [23:0] prod = slope * frac;
wire signed [23:0] delta = (prod + 24'sd{1<<(k-1)}) >>> {k};
wire [10:0] interp = points_out + delta;"""]
        else:
            raise ValueError(mode)
        lines += ['wire [10:0] corr = |mag[11:10] ? 0 : interp;']
    return '\n'.join(lines+['always @(posedge clk) result <= base - corr;','endmodule'])


def run(configs,folder,builder,latency=2):
    with tempfile.TemporaryDirectory() as tmp,(folder/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode intervals seed luts carries dffs cells MHz'.split())
        for label,n,ref in configs:
            (path/'design.v').write_text(builder(label,n))
            script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            net = json.loads((path/'net.json').read_text())['modules']['top']
            check_cells(net,CODES%4096,ref%131072,latency)
            types = [c['type'] for c in net['cells'].values()]
            counts = [types.count('SB_LUT4'),types.count('SB_CARRY'),
                      sum(c.startswith('SB_DFF') for c in types)]
            for seed in (1,2,3):
                out.writerow([label,n,seed,*counts,*place(path,seed)])
                f.flush()


if __name__=='__main__':
    choices = [('relu',0),('nearest',32),('nearest',128),('linear',16),('linear',32),
               ('linear',64),('linear',128),('fold',0)]
    run([(m,n,table(m,n)[0]) for m,n in choices],ROOT,rtl)
