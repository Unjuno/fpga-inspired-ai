"""Exhaust all 16-input planes after separate iCE40 mapping."""
import csv
import json
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
for stage in (139,76):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from partition import order,cost
from distributed import partial
from datapath import check_cells


def circuit(w,ix):
    pins = ','.join(f'data[{i}]' for i in reversed(ix))
    return f"""module top(input [15:0] data,output [15:0] result);
wire [15:0] x = {{{pins}}};
{partial([w[i] for i in ix],4)}
assign result = value;
endmodule
"""


def main():
    weights = json.loads((ROOT.parent/'stage137/weights.json').read_text())
    codes = np.arange(65536)
    patterns = (codes[:,None]>>np.arange(16))&1
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('row mode functions luts carries patterns'.split())
        for row,w in enumerate(weights):
            jobs = []
            for mode in ('direct','compact','lut'):
                ix = order(w,mode)
                (path/f'{mode}.v').write_text(circuit(w,ix))
                jobs += ['design -reset',f'read_verilog {mode}.v',
                         f'synth_ice40 -nobram -top top -json {mode}.json']
            (path/'run.ys').write_text('\n'.join(jobs)+'\n')
            subprocess.run(['yowasp-yosys','-q','-s','run.ys'],cwd=path,check=True)
            for mode in ('direct','compact','lut'):
                ix = order(w,mode)
                score = sum(cost(tuple(w[k] for k in ix[i:i+4])) for i in range(0,16,4))
                net = json.loads((path/f'{mode}.json').read_text())['modules']['top']
                check_cells(net,codes,(patterns@w)&65535,latency=0)
                types = [c['type'] for c in net['cells'].values()]
                out.writerow([row,mode,score,types.count('SB_LUT4'),types.count('SB_CARRY'),len(codes)])
            f.flush()


if __name__=='__main__':
    main()
