"""Insert a whole-level pipeline boundary and verify clocked iCE40 cells."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage59'))
import route
from simulate import simulate


def source(q,cuts):
    lines = ['module top(input clk, input [127:0] data, output reg [15:0] result);',
             'reg [127:0] x;', 'always @(posedge clk) x <= data;']
    def node(level,name,expr,lo,hi):
        bits = int(max(-lo-1,hi)).bit_length()+1
        if level in cuts:
            lines.append(f'reg signed [{bits-1}:0] {name};')
            lines.append(f'always @(posedge clk) {name} <= {expr};')
        else:
            lines.append(f'wire signed [{bits-1}:0] {name} = {expr};')
        return name,lo,hi
    wires = []
    for i,w in enumerate(q):
        lines.append(f'wire signed [7:0] x{i} = x[{i*8} +: 8];')
        lo,hi = sorted((-128*w,127*w))
        wires.append(node(0,f'v{i}',f'x{i} * ({w})',lo,hi))
    for level in range(1,5):
        new = []
        for i in range(0,len(wires),2):
            a,b = wires[i:i+2]
            new.append(node(level,f's{level}_{i}',f'{a[0]} + {b[0]}',a[1]+b[1],a[2]+b[2]))
        wires = new
    return '\n'.join(lines+[f'always @(posedge clk) result <= {wires[0][0]};','endmodule'])




def main():
    with (ROOT.parent/'stage56/raw.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['matrix'].startswith('blocks.0.')
                and r['row']=='0' and r['order']=='original']
    with tempfile.TemporaryDirectory() as tmp, (ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('matrix cuts latency seed cells MHz'.split())
        for row in rows:
            q = np.array(json.loads(row['weights']))
            for cuts in ((),(0,),(1,),(2,),(3,),(0,2),(1,3),(0,1,2,3)):
                (path/'design.v').write_text(source(q,cuts))
                script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
                subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())['modules']['top']
                simulate(net,q,len(cuts)+2)
                for seed in (1,2,3):
                    out.writerow([row['matrix'],str(cuts),len(cuts)+1,seed,*route.place(path,seed)])
                    f.flush()


if __name__=='__main__':
    main()
