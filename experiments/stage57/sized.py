"""Explicitly size every product and intermediate adder in stage 56."""
import csv
import json
import subprocess
from pathlib import Path
import sys
import tempfile
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage56'))
import dot


def rtl(q,order):
    lines = ['module top(input [127:0] x, output [15:0] y);']
    def node(name, expr, lo, hi):
        bits = 1+int(max(-lo-1,hi)).bit_length()
        lines.append(f'wire signed [{bits-1}:0] {name} = {expr};')
        return name,lo,hi
    wires = []
    for i,w in enumerate(q):
        lines.append(f'wire signed [7:0] x{i} = x[{i*8} +: 8];')
        lo,hi = sorted((-128*w,127*w))
        wires.append(node(f'v{i}',f'x{i} * ({w})',lo,hi))
    if order=='magnitude':
        wires = [wires[i] for i in np.argsort(abs(q))]
    for level in range(4):
        new = []
        for i in range(0,len(wires),2):
            a,b = wires[i:i+2]
            new.append(node(f's{level}_{i}',f'{a[0]} + {b[0]}',a[1]+b[1],a[2]+b[2]))
        wires = new
    return '\n'.join(lines+[f'assign y = {wires[0][0]};','endmodule'])


def main():
    with (ROOT.parent/'stage56/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        commands = []
        for i,row in enumerate(rows):
            q = np.array(json.loads(row['weights']))
            (path/f'{i}.v').write_text(rtl(q,row['order']))
            commands += ['design -reset',f'read_verilog {i}.v',
                         'synth -top top -noabc','abc -lut 4','clean',f'write_json {i}.json']
        (path/'map.ys').write_text('\n'.join(commands)+'\n')
        subprocess.run(['yowasp-yosys','-q','-s','map.ys'],cwd=path,check=True)
        with (ROOT/'raw.csv').open('w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow('matrix row order fixed_luts fixed_levels sized_luts sized_levels'.split())
            for i,row in enumerate(rows):
                net = json.loads((path/f'{i}.json').read_text())['modules']['top']
                q = np.array(json.loads(row['weights']))
                out.writerow([row['matrix'],row['row'],row['order'],row['luts'],
                              row['levels'],*dot.check(net,q)])


if __name__=='__main__':
    main()
