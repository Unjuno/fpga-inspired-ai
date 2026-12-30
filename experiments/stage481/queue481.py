"""Attach a real FIFO to the folded head. Compare against Stage 480."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage480'))
from supply480 import arrival
from fold477 import T, Decoder, build, corpus, operands, frozen, fields, pack, encoded, fold, simulate

TB = """module tb;
reg clk=0,reset=1,valid,first,last;
reg [31:0] din;
wire ready,result;
wire [31:0] bus;
wire [59:0] sums;
head dut(clk,reset,valid,first,last,din,ready,bus,result,sums);
reg [31:0] words[0:NWORDS-1],codes[0:NWORDS-1];
reg [59:0] expected[0:NWORDS/4-1];
integer i,j=0,k=0,p=0,phase=0,peak=0,stalls=0,fd,issued=-10,free_at=0;
integer due[0:NWORDS/4-1];
initial begin
    $readmemh("words.hex",words);
    $readmemh("codes.hex",codes);
    $readmemh("sums.hex",expected);
    #1 clk=1; #1 clk=0; reset=0;
    for(i=0;k<NWORDS/4;i=i+1) begin
        valid=j<NWORDS && phase<BURST;
        first=j%4==0; last=j%4==3;
        din=valid ? words[j] : 0;
        #1;
        if(ready!==((j-p)<DEP || i>=free_at)) $fatal(1,"ready %d",i);
        if(valid && !ready) stalls=stalls+1;
        else begin
            phase=(phase+1)%(4*BURST);
            if(valid) j=j+1;
        end
        clk=1; #1 clk=0;
        if(i==issued+1 && bus!==codes[p-1]) $fatal(1,"bus %d",i);
        if(p<j && i>=free_at) begin
            if(p%4==3) due[p/4]=i+4+SLOTS;
            issued=i; free_at=i+SLOTS; p=p+1;
        end
        if(dut.count!==(j-p)) $fatal(1,"count %d",i);
        if(j-p>peak) peak=j-p;
        if(result!==(k<p/4 && due[k]==i)) $fatal(1,"valid %d",i);
        if(result) begin
            if(sums!==expected[k]) $fatal(1,"sum %d",k);
            k=k+1;
        end
        if(i>NWORDS*12) $fatal(1,"timeout");
    end
    fd=$fopen("counts","w"); $fdisplay(fd,"%d %d %d",peak,stalls,i); $fclose(fd);
end
endmodule
"""


def design(codes,s,d,kind):
    assert kind in ('ring','shift')
    wrapper = (ROOT/'fifo.v').read_text().replace('DEPTH=6',f'DEPTH={d}').replace('RING=0',f'RING={int(kind=="ring")}')
    return fold(codes,s).replace('module head(','module core(')+wrapper


def prepare(path,data,order,codes):
    words = pack(fields(data,order))
    sums = ((data[2].reshape(-1,4)&32767)<<(15*np.arange(4))).sum(1)
    np.savetxt(path/'words.hex',words,fmt='%08x')
    np.savetxt(path/'codes.hex',encoded(data,order,codes),fmt='%08x')
    np.savetxt(path/'sums.hex',sums,fmt='%015x')
    return len(words)


def verify(path,src,n,s,d,burst):
    tb = TB.replace('NWORDS',str(n)).replace('SLOTS',str(s)).replace('DEP',str(d)).replace('BURST',str(burst))
    simulate(path,src,tb)
    actual = list(map(int,(path/'counts').read_text().split()))
    offered,stalls,peak = arrival(s,d,burst,n)
    assert actual==[peak,stalls,len(offered)+4+s]
    return actual


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    order,codes = frozen(116,operands(dec,train,4))
    n = prepare(path,operands(dec,test,1,8),order,codes)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('kind mode burst depth peak stalls cycles'.split())
        for kind in ('shift','ring'):
            for s in (1,2,4):
                for burst,d in [(1,1),(8,1),(8,4),(8,6),(8,8)]:
                    stats = verify(path,design(codes,s,d,kind),n,s,d,burst)
                    out.writerow([kind,f'p{4//s}',burst,d,*stats])
                    f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
