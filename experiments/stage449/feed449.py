"""Add a registered feeder and hardwired four-way permutation selector."""
from pathlib import Path
import sys
import csv
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage445'))
from vectors445 import T,Decoder,build,corpus,operands,streams,simulate,design
from projection import route

TB="""module tb;
reg clk=0,reset=1,valid;
reg [6:0] beat;
reg [31:0] group_x;
reg [23:0] weights;
wire result;
wire [59:0] sums;
feed dut(clk,reset,valid,beat,group_x,weights,result,sums);
reg [55:0] inputs[0:BEATS-1];
reg [59:0] expected[0:BEATS/4-1];
integer i;
initial begin
    $readmemh("inputs.hex",inputs);
    $readmemh("sums.hex",expected);
    #1 clk=1; #1 clk=0; reset=0;
    for(i=0;i<BEATS+3;i=i+1) begin
        valid=i<BEATS;
        beat=((i/16)%24)*4+i%4;
        {weights,group_x}=valid ? inputs[i] : 0;
        #1 clk=1; #1 clk=0;
        if(result!==(i>=6 && (i-6)%4==0)) $fatal(1,"valid %d",i);
        if(result && sums!==expected[(i-6)/4]) $fatal(1,"sum %d",i);
    end
end
endmodule
"""


def selector(order):
    if order is None:
        return 'assign select=index[1:0];'
    bits=sum(int(i)<<(2*j) for j,i in enumerate(order.flatten()))
    return f"localparam [255:0] LUT=256'h{bits:064x};\nassign select=LUT[index*2 +: 2];"


@T.inference_mode()
def main(api,path):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    x,q,sums=operands(Decoder(api,116),rows,0)
    with (ROOT.parent/'stage447'/'orders.csv').open() as f:
        joint=np.array([[int(r[k]) for k in 'abcd'] for r in csv.DictReader(f)
                        if r['order']=='joint' and r['seed']=='116'])
    inputs=np.repeat(((x&255)<<(8*np.arange(4))).sum(-1).flatten(),16)
    expected=((sums.reshape(-1,4)&32767)<<(15*np.arange(4))).sum(1)
    np.savetxt(path/'sums.hex',expected,fmt='%015x')
    with (ROOT/'raw.csv').open('w') as f:
        f.write('variant,seed,cells,ram,mhz,beats\n')
        for name,order in [('identity',None),('joint',joint)]:
            _,b=streams(x,q,order)
            words=inputs+((b&63)<<(32+6*np.arange(4))).sum(1)
            np.savetxt(path/'inputs.hex',words,fmt='%014x')
            for mode in ('dense','both'):
                variant=name+'_'+mode
                src=design(mode)+(ROOT/'feed.v').read_text().replace('SELECTOR',selector(order))
                simulate(path,src,TB.replace('BEATS',str(len(inputs))))
                route(path,path,variant,'feed',[len(inputs)])
                f.write((path/f'rows_{variant}.csv').read_text())
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp),Path(tmp))
