"""Verify partial-product pipelines with exhaustive pairs and real streams."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage470'))
from pipeline470 import T, Decoder, corpus, build, operands, frozen, source
from combined458 import fields, pack
from dot455 import simulate

TB = """module tb;
reg clk=0,reset=1,valid,first,last;
reg [31:0] din;
wire [31:0] bus;
wire result;
wire [59:0] sums;
head dut(clk,reset,valid,first,last,din,bus,result,sums);
reg [34:0] words[0:CYCLES-1];
reg [60:0] expected[0:CYCLES-1];
integer i;
initial begin
    $readmemh("words.hex",words);
    $readmemh("sums.hex",expected);
    #1 clk=1; #1 clk=0; reset=0;
    for(i=0;i<CYCLES;i=i+1) begin
        {valid,first,last,din}=words[i];
        #1 clk=1; #1 clk=0;
        if(result!==expected[i][60]) $fatal(1,"valid %d",i);
        if(result && sums!==expected[i][59:0]) $fatal(1,"sum %d",i);
    end
end
endmodule
"""


def vectors(path,xs,bubbles,latency=5):
    n = len(xs[0])
    x = (xs[0]^128)-128
    b = (np.stack(xs[1:],axis=1)^32)-32
    sums = (x[:,None]*b).reshape(-1,4,4).sum(1)
    assert sums.min()>=-16384 and sums.max()<16384
    ticks = np.arange(n)
    if bubbles:
        ticks += np.cumsum(np.random.default_rng(471).integers(0,3,size=n))
    words = np.zeros(ticks[-1]+latency+1,dtype=np.int64)
    words[ticks] = pack(xs) | (1<<34) | ((np.arange(n)%4==0).astype(int)<<33) | ((np.arange(n)%4==3).astype(int)<<32)
    expected = np.zeros_like(words)
    expected[ticks[3::4]+latency] = (1<<60) | (((sums&32767)<<(15*np.arange(4))).sum(1))
    np.savetxt(path/'words.hex',words,fmt='%09x')
    np.savetxt(path/'sums.hex',expected,fmt='%016x')
    return len(words),sums


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    api = build(path)
    pairs = np.arange(256*64)
    exhaustive = [pairs>>6]+[np.where(pairs%4==i,pairs&63,0) for i in range(4)]
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head mode trace beats cycles lane_sums'.split())
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            data = operands(dec,test,1,32)
            for trace,xs in [('pairs',exhaustive),('native',fields(data,order))]:
                cycles,sums = vectors(path,xs,trace=='pairs')
                if trace=='native':
                    assert np.array_equal(sums.reshape(data[2].shape),data[2])
                for k in (2,3,4):
                    simulate(path,source(codes,k),TB.replace('CYCLES',str(cycles)))
                    out.writerow([head,f'split{k}',trace,len(xs[0]),cycles,sums.size])
                    f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
