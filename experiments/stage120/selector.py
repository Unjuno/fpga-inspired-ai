"""Compare parallel insertion and pipelined compare-exchange for one bank."""
import csv
import random
import subprocess
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage59'))
from route import place


def rtl(width,depth,pipe):
    n = width+12
    lines = [f"""module top(input clk, reset, valid, input [{width-1}:0] score,
input [10:0] id, output [{n*depth-1}:0] result);
reg [{n-1}:0] x;
always @(posedge clk) x <= reset ? 0 : {{valid, ~score[{width-1}],score[{width-2}:0],~id}};"""]
    for i in range(depth):
        source = 'x' if i==0 or not pipe else f'pass{i-1}'
        lines += [f'reg [{n-1}:0] q{i};',
                  f'assign result[{i*n} +: {n}] = q{i};',
                  f'wire win{i} = {source} > q{i};']
        update = source
        if i and not pipe:
            update = f'(win{i-1} ? q{i-1} : x)'
        lines.append(f'always @(posedge clk) q{i} <= reset ? 0 : (win{i} ? {update} : q{i});')
        if pipe and i+1<depth:
            lines += [f'reg [{n-1}:0] pass{i};',
                      f'always @(posedge clk) pass{i} <= reset ? 0 : (win{i} ? q{i} : {source});']
    return '\n'.join(lines+['endmodule'])


def verify(path,width,depth):
    rng = random.Random(120)
    n = width+12
    tb = [f"""module tb;
reg clk=0,reset=0,valid=0;
reg [{width-1}:0] score;
reg [10:0] id;
wire [{n*depth-1}:0] result;
top dut(clk,reset,valid,score,id,result);
initial begin"""]
    for case in range(32):
        ids = rng.sample(range(2048),128)
        scores = [rng.randrange(1<<width) for _ in ids]
        if case<4:
            scores = [[0,1<<(width-1),(1<<(width-1))-1,1][case]]*128
        if case in (4,5):
            scores.sort(key=lambda x:x^(1<<(width-1)),reverse=case==5)
        keys = []
        tb.append('reset=1; #1 clk=1; #1 clk=0; reset=0;')
        for s,t in zip(scores,ids):
            if rng.random()<0.1:
                tb.append('valid=0; #1 clk=1; #1 clk=0;')
            tb.append(f'valid=1; score={s}; id={t}; #1 clk=1; #1 clk=0;')
            keys.append((1<<(n-1))|((s^(1<<(width-1)))<<11)|(2047-t))
        expect = sum(k<<(i*n) for i,k in enumerate(sorted(keys,reverse=True)[:depth]))
        tb.append(f'valid=0; repeat({depth}) begin #1 clk=1; #1 clk=0; end')
        tb.append(f"if (result !== {n*depth}'h{expect:x}) $fatal(1,\"case {case}\");")
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits depth pipeline seed cells MHz'.split())
        for width in (12,20,24):
            for depth in (1,2,3):
                for pipe in range(1 if depth==1 else 2):
                    (path/'design.v').write_text(rtl(width,depth,pipe))
                    verify(path,width,depth)
                    script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
                    subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                    for seed in (1,2,3):
                        out.writerow([width,depth,pipe,seed,*place(path,seed)])
                        f.flush()


if __name__=='__main__':
    main()
