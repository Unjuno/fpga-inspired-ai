"""Replay live dispatches and stress phase wrap, ties and full-scale sums."""
from pathlib import Path
import csv
import random
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
sys.path.insert(0,str(ROOT.parent/'stage401'))
from projection import simulate,route
from online401 import Controller,ARMS

TB="""module tb;
reg clk=0,reset,commit;
reg [2:0] ctx;
reg [19:0] sample_us;
wire [1:0] arm;
wire probe;
integer f,i,r,a,p;
history dut(clk,reset,ctx,commit,sample_us,arm,probe);
initial begin
    f=$fopen("vectors","r");
    for(i=0;i<CYCLES;i=i+1) begin
        r=$fscanf(f,"%d %d %d %d %d %d",reset,ctx,commit,sample_us,a,p);
        #1;
        if(r!=6 || (!reset && (arm!==a[1:0] || probe!==p[0]))) $fatal(1,"cycle %d",i);
        #1 clk=1; #1 clk=0;
    end
end
endmodule
"""


def vectors(path,n):
    rng=random.Random(403)
    lines=[]
    live=commits=0

    def reset():
        lines.append('1 0 0 0 0 0')
        return Controller()

    def beat(idx,us,commit):
        nonlocal commits
        arm,probe=ctrl.choose(idx)
        lines.append(f'0 {idx} {commit} {us} {ARMS.index(arm)} {probe}')
        if commit:
            ctrl.update(idx,arm,us)
            commits+=1

    if n==6:
        with (ROOT.parent/'stage401'/'raw.csv').open() as f:
            for r in csv.DictReader(f):
                if r['policy']!='aware':
                    continue
                if r['phase']==r['step']=='0':
                    ctrl=reset()
                idx=2*('1','2','4').index(r['cores'])+int(r['cap']=='32')
                assert ctrl.choose(idx)==(r['arm'],int(r['probe']))
                beat(idx,int(r['feedback_us']),1)
                live+=1
    ctrl=reset()
    for i in range(2048):
        idx=rng.randrange(n)
        for _ in range(rng.randrange(3)):
            beat(idx,rng.randrange(1<<20),0)
        us=1048575 if i<128 else rng.choice((1,1048575,rng.randrange(1,1<<20)))
        beat(idx,us,1)
    (path/'vectors').write_text('\n'.join(lines)+'\n')
    return [n,len(lines),commits,live]


if __name__=='__main__':
    result='method,seed,cells,ram,mhz,contexts,cycles,commits,live\n'
    for n in (1,6):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)
            fields=vectors(path,n)
            src=(ROOT/'history.v').read_text().replace('N=6',f'N={n}')
            simulate(path,src,TB.replace('CYCLES',str(fields[1])))
            route(path,path,str(n),'history',fields)
            result+=(path/f'rows_{n}.csv').read_text()
    (ROOT/'raw.csv').write_text(result)
