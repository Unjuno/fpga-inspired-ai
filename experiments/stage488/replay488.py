"""Replay every pair of requests from the policy search."""
from pathlib import Path
import sys
import csv
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage487'))
from policy487 import trial, PATTERNS, MODES, SEEDS, RESERVES

TB = """module tb;
reg clk=0,reset,service;
reg [1:0] req,want;
reg [9:0] id0,id1,expected;
reg fire;
wire [1:0] grant;
wire issue;
wire [9:0] job;
dispatch dut(clk,reset,req,id0,id1,service,grant,issue,job);
reg [36:0] words[0:N-1];
integer i;
initial begin
    $readmemh("trace.hex",words);
    for(i=0;i<N;i=i+1) begin
        {reset,req,id0,id1,service,want,fire,expected}=words[i];
        #1;
        if(!reset && {grant,issue,job}!=={want,fire,expected}) $fatal(1,"dispatch %d",i);
        clk=1; #1 clk=0;
    end
end
endmodule
"""


def design(r,m):
    return (ROOT/'dispatch.v').read_text().replace('RESERVE=1',f'RESERVE={r}').replace('parameter RESERVE='+str(r)+', MODE=0',f'parameter RESERVE={r}, MODE={MODES.index(m)}')


def stream(r,m):
    for pattern in PATTERNS:
        for seed in SEEDS:
            yield 1<<36
            trace = []
            list(trial(pattern,seed,r,m,trace))
            for req,a,b,service,grant,issue,job in trace:
                yield req<<34 | a<<24 | b<<14 | service<<13 | grant<<11 | issue<<10 | job


def main(path):
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('reserve mode cycles grants issues'.split())
        for r in RESERVES:
            for m in MODES:
                words = list(stream(r,m))
                (path/'trace.hex').write_text(''.join(f'{v:010x}\n' for v in words))
                (path/'design.v').write_text(design(r,m))
                (path/'tb.v').write_text(TB.replace('N',str(len(words))))
                subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
                subprocess.run(['vvp','sim'],cwd=path,check=True)
                out.writerow([r,m,len(words),sum(bool(v&6144) for v in words),sum((v>>10)&1 for v in words)])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
