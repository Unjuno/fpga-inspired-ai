"""Bit-serial distributed arithmetic on the Stage 59 dot products."""
import csv
import json
import random
import subprocess
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage59'))
from route import place


def weights():
    with (ROOT.parent/'stage56/raw.csv').open() as f:
        for row in csv.DictReader(f):
            if row['row']=='0' and row['order']=='original' and row['matrix'].startswith('blocks.0.'):
                yield row['matrix'],json.loads(row['weights'])


def partial(w,group):
    lines,terms = [],[]
    for i in range(0,16,group):
        a = w[i:i+group]
        width = 1+sum(map(abs,a)).bit_length()
        name = f'part{i}'
        lines.append(f'reg signed [{width-1}:0] {name};')
        lines.append(f'always @* case (x[{i} +: {len(a)}])')
        for k in range(1<<len(a)):
            total = sum(v for j,v in enumerate(a) if (k>>j)&1)
            lines.append(f"  {len(a)}'d{k}: {name} = {total};")
        lines.append('endcase')
        terms.append(name)
    while len(terms)>1:
        terms = [f'({a}+{b})' for a,b in zip(terms[::2],terms[1::2])] + (terms[-1:] if len(terms)%2 else [])
    return '\n'.join(lines+[f'wire signed [15:0] value = {terms[0]};'])


def design(w,group,pipe):
    mid = """reg signed [15:0] v;
reg init;
always @(posedge clk) begin v <= value; init <= start; end""" if pipe else """
wire signed [15:0] v = value;
wire init = start;"""
    return f"""module top(input clk,first,input [15:0] data,output reg signed [15:0] result);
reg [15:0] x;
reg start;
always @(posedge clk) begin x <= data; start <= first; end
{partial(w,group)}
{mid}
always @(posedge clk) result <= init ? -v : (result <<< 1) + v;
endmodule
"""


def vectors():
    rng = random.Random(134)
    yield from ([k]*16 for k in (-128,-1,0,1,127))
    for i in range(16):
        yield [(-128 if j==i else 0) for j in range(16)]
    for _ in range(256):
        yield [rng.randrange(-128,128) for _ in range(16)]


def verify(path,w,pipe):
    tb = ['''module tb;
reg clk=0,first=0;
reg [15:0] data;
wire [15:0] result;
top dut(clk,first,data,result);
initial begin''']
    expected = {}
    cycle = 0
    for row in list(vectors())+[[0]*16]:
        expected[cycle+8+pipe] = sum(x*y for x,y in zip(w,row))
        for bit in reversed(range(8)):
            val = sum(((x>>bit)&1)<<i for i,x in enumerate(row))
            tb.append(f'first={int(bit==7)}; data={val}; #1 clk=1; #1 clk=0;')
            if cycle in expected:
                tb.append(f"""if (result !== 16'h{expected[cycle]%65536:x}) $fatal(1,"cycle {cycle}");""")
            cycle += 1
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def run(folder,configs,builder,check):
    with tempfile.TemporaryDirectory() as tmp,(folder/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('matrix group pipe seed cells MHz'.split())
        for matrix,w in weights():
            for group,pipe in configs:
                (path/'design.v').write_text(builder(w,group,pipe))
                check(path,w,pipe)
                script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
                subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                for seed in (1,2,3):
                    out.writerow([matrix,group,pipe,seed,*place(path,seed)])
                    f.flush()


if __name__=='__main__':
    run(ROOT,[(g,p) for g in (1,2,4,8) for p in (0,1)],design,verify)
