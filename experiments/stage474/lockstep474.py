"""Compare internal pipeline state through bubbles and synchronous flushes."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage473'))
from early473 import T, Decoder, build, corpus, operands, frozen, early, source, simulate


def rename(src,name):
    return src.replace('module dot ',f'module dot_{name} ').replace(
        'dot mac(',f'dot_{name} mac(').replace('module head(',f'module {name}(')


def state(d):
    paths = ['bus','result','sums','mac.xbus','mac.wbus','mac.enables','mac.pbus']
    paths += [f'mac.lane[{i}].{v}' for i in range(4) for v in ('hi','lo','e2','e3')]
    return '{'+','.join(d+'.'+k for k in paths)+'}'


def bench(n):
    return f"""module tb;
reg clk=0,reset,valid,first,last;
reg [31:0] din;
reg [35:0] words[0:{n-1}];
integer i,f,results=0,active=0;
refhead r(clk,reset,valid,first,last,din,,,);
earlybus b(clk,reset,valid,first,last,din,,,);
ahead a(clk,reset,valid,first,last,din,,,);
initial begin
    $readmemh("trace.hex",words);
    for(i=0;i<{n};i=i+1) begin
        {{reset,valid,first,last,din}}=words[i];
        #1 clk=1; #1 clk=0;
        if((^{state('r')})===1'bx) $fatal(1,"unknown %d",i);
        if({state('r')}!=={state('a')}) $fatal(1,"ahead %d",i);
        if({state('r')}!=={state('b')}) $fatal(1,"bus %d",i);
        results=results+r.result;
        active=active+$countones(r.mac.enables);
    end
    f=$fopen("counts","w");
    $fdisplay(f,"%d %d",results,active);
    $fclose(f);
end
endmodule
"""


def trace(seed):
    rng = np.random.default_rng(seed)
    n = 24000
    reset = rng.random(n)<0.015
    reset[0] = True
    valid = rng.random(n)<0.74
    data = rng.integers(0,1<<32,size=n)
    for offset,w in zip((0,8,14,20,26),(8,6,6,6,6)):
        data[rng.random(n)<0.3] &= ~(((1<<w)-1)<<offset)
    phase = 0
    for i in range(n):
        if reset[i]:
            phase = 0
            data[i] |= 1<<35
        elif valid[i]:
            data[i] |= (1<<34) | (int(phase==0)<<33) | (int(phase==3)<<32)
            phase = (phase+1)%4
    return data,int(reset.sum()),int((~reset & ~valid).sum())


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head cycles resets bubbles results active'.split())
        for head in (116,117,118):
            _,codes = frozen(head,operands(Decoder(api,head),train,4))
            src = (rename(source(codes,3),'refhead')+rename(early(codes,'bus'),'earlybus')
                   +rename(early(codes,'ahead'),'ahead'))
            words,resets,bubbles = trace(head)
            np.savetxt(path/'trace.hex',words,fmt='%09x')
            simulate(path,src,bench(len(words)))
            out.writerow([head,len(words),resets,bubbles,*(path/'counts').read_text().split()])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
