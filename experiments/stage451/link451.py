"""Registered parity encoder and inverse with an observable link."""
import csv
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage450'))
from code450 import WIDTHS, T, Decoder, corpus, build, lanes
from projection import simulate,route


def logic(src,dst,codes):
    lines = []
    base = 0
    for w,c in zip(WIDTHS,codes):
        inputs = np.arange(1<<w)
        ref = np.zeros_like(inputs)
        for j in range(w):
            bits = [i for i in range(w) if c[1<<i] & (1<<j)]
            expr = ' ^ '.join(f'{src}[{base+i}]' for i in bits)
            lines.append(f'assign {dst}[{base+j}] = {expr};')
            ref |= (np.bitwise_count(inputs & sum(1<<i for i in bits)).astype(int)%2)<<j
        assert np.array_equal(ref,c)
        base += w
    return '\n'.join(lines)


def design(codes):
    return f"""module link(input clk,input [31:0] din,
output reg [31:0] bus,output reg [31:0] dout);
reg [31:0] x;
wire [31:0] enc,dec;
{logic('x','enc',codes)}
{logic('bus','dec',[np.argsort(c) for c in codes])}
always @(posedge clk) begin
    x<=din;
    bus<=enc;
    dout<=dec;
end
endmodule
"""


TB = """module tb;
reg clk=0;
reg [31:0] din,words[0:NWORDS-1],codes[0:NWORDS-1];
wire [31:0] bus,dout;
link dut(clk,din,bus,dout);
integer i;
initial begin
    $readmemh("words.hex",words);
    $readmemh("codes.hex",codes);
    for(i=0;i<NWORDS+2;i=i+1) begin
        din=i<NWORDS ? words[i] : 0;
        #1 clk=1; #1 clk=0;
        if(i>=1 && i<=NWORDS && bus!==codes[i-1]) $fatal(1,"bus %d",i);
        if(i>=2 && dout!==words[i-2]) $fatal(1,"decode %d",i);
    end
end
endmodule
"""


def pack(fields):
    return sum(x<<shift for x,shift in zip(fields,(0,8,14,20,26)))


@T.inference_mode()
def main(path, output=ROOT, source='stage450', modes=('binary','gray','xor2','xor3','full')):
    assert T.get_num_threads()==1
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    fields = lanes(dec,test,0)
    np.savetxt(path/'words.hex',pack(fields),fmt='%08x')
    with (ROOT.parent/source/'maps.csv').open() as f:
        maps = {(r['mode'],int(r['lane'])):np.array(list(bytes.fromhex(r['codes'])))
                for r in csv.DictReader(f) if r['seed']=='116'}
    with (output/'raw.csv').open('w') as f:
        f.write('mode,seed,cells,ram,mhz,beats\n')
        for mode in modes:
            codes = [maps[mode,i] for i in range(5)]
            stream = pack([c[x] for c,x in zip(codes,fields)])
            np.savetxt(path/'codes.hex',stream,fmt='%08x')
            simulate(path,design(codes),TB.replace('NWORDS',str(len(stream))))
            route(path,path,mode,'link',[len(stream)])
            f.write((path/f'rows_{mode}.csv').read_text())
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
