"""Exhaustively test the mapped multi-output combinational planes."""
from pathlib import Path
import csv
import json
import sys
import tempfile
import subprocess
import numpy as np
ROOT = Path(__file__).resolve().parent
for stage in (143,76):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from shared import tables,plan
from datapath import check_cells


def circuit(groups):
    links = [f'assign result[{16*j} +: 16] = value{j};' for j in range(len(groups))]
    return f"""module top(input [15:0] data,output [{len(groups)*16-1}:0] result);
wire [15:0] x = data;
""" + tables(groups)+'\n'+'\n'.join(links)+'\nendmodule\n'


def main():
    weights = json.loads((ROOT.parent/'stage137/weights.json').read_text())
    plans = json.loads((ROOT.parent/'stage144/plans.json').read_text())
    codes = np.arange(65536)
    patterns = (codes[:,None]>>np.arange(16))&1
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rows mode luts carries checks'.split())
        for n in (4,8,16):
            rows = weights[:n]
            for mode in ('compact','lut','share','joint_lut','joint_share'):
                if mode.startswith('joint_'):
                    records = plans[f"{n}_{mode[6:]}"]
                    groups = [[tuple(map(tuple,g)) for g in row] for row in records]
                else:
                    groups = plan(rows,mode)
                (path/'design.v').write_text(circuit(groups))
                script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
                subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())['modules']['top']
                bits = net['ports']['result']['bits']
                for j,w in enumerate(rows):
                    net['ports']['result']['bits'] = bits[16*j:16*j+16]
                    check_cells(net,codes,(patterns@w)&65535,latency=0)
                types = [c['type'] for c in net['cells'].values()]
                out.writerow([n,mode,types.count('SB_LUT4'),types.count('SB_CARRY'),n*len(codes)])
                f.flush()


if __name__=='__main__':
    main()
