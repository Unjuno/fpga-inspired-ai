"""Route a registered coded link directly into a four-lane dot product."""
import csv
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage454'))
from recode454 import T, Decoder, corpus, build, operands, fields, pack, variants
from link451 import logic, simulate, route
from vectors445 import design


def circuit(codes,mode):
    return design(mode)+f"""
module head(input clk,input reset,input valid,input first,input last,
input [31:0] din,output reg [31:0] bus,output result,output [59:0] sums);
reg [31:0] x;
reg [2:0] a,b;
wire [31:0] enc,dec;
{logic('x','enc',codes)}
{logic('bus','dec',[np.argsort(c) for c in codes])}
always @(posedge clk) begin
    if(reset) begin
        a<=0; b<=0; x<=0; bus<=0;
    end else begin
        a<={{valid,first,last}};
        b<=a;
        if(valid) x<=din;
        if(a[2]) bus<=enc;
    end
end
dot mac(clk,reset,b[2],b[1],b[0],dec[7:0],dec[31:8],result,sums);
endmodule
"""


TB = """module tb;
reg clk=0,reset=1,valid,first,last;
reg [31:0] din,words[0:N-1],codes[0:N-1],prev;
reg [59:0] expected[0:N/4-1];
wire [31:0] bus;
wire result;
wire [59:0] sums;
head dut(clk,reset,valid,first,last,din,bus,result,sums);
integer i,f,changes=0;
initial begin
    $readmemh("words.hex",words);
    $readmemh("codes.hex",codes);
    $readmemh("sums.hex",expected);
    #1 clk=1; #1 clk=0; reset=0;
    for(i=0;i<N+4;i=i+1) begin
        valid=i<N; first=i%4==0; last=i%4==3;
        din=valid ? words[i] : 0;
        prev=bus;
        #1 clk=1; #1 clk=0;
        if(i>=1 && i<=N && bus!==codes[i-1]) $fatal(1,"bus %d",i);
        if(i>=1 && i<=N && dut.dec!==words[i-1]) $fatal(1,"decode %d",i);
        if(result!==(i>=7 && (i-7)%4==0)) $fatal(1,"valid %d",i);
        if(result && sums!==expected[(i-7)/4]) $fatal(1,"sum %d",i);
        prev=prev^bus;
        changes=changes+$countones(prev);
    end
    f=$fopen("counts","w");
    $fdisplay(f,"%d",changes);
    $fclose(f);
end
endmodule
"""


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    data = operands(dec,test,0)
    expected = ((data[2].reshape(-1,4)&32767)<<(15*np.arange(4))).sum(1)
    np.savetxt(path/'sums.hex',expected,fmt='%015x')
    with (ROOT.parent/'stage454/raw.csv').open() as f:
        ref = {r['variant']:int(r['total']) for r in csv.DictReader(f)
               if r['seed']=='116' and r['block']=='0'}
    with (ROOT/'raw.csv').open('w') as f:
        f.write('variant,seed,cells,ram,mhz,beats,changes\n')
        for name,order,codes in variants(116,operands(dec,train,4)):
            if name.startswith('joint') and name.endswith('identity') and 'binary' not in name:
                continue
            xs = fields(data,order)
            n = len(xs[0])
            np.savetxt(path/'words.hex',pack(xs),fmt='%08x')
            np.savetxt(path/'codes.hex',pack([c[x] for c,x in zip(codes,xs)]),fmt='%08x')
            for mode in (['dense','both'] if order is not None or 'binary' in name else ['dense']):
                variant = name+'_'+mode
                simulate(path,circuit(codes,mode),TB.replace('N',str(n)))
                count = int((path/'counts').read_text())
                assert count==ref[name]
                route(path,path,variant,'head',[n,count])
                f.write((path/f'rows_{variant}.csv').read_text())
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
