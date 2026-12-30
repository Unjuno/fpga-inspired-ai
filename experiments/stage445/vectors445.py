"""Replay native integer head operands through a four-lane accumulator."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np
ROOT=Path(__file__).resolve().parent
for n in (446,441):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from bench441 import T,Decoder,corpus,pack,build,capture,project
from route446 import MODES,simulate,design

TB="""module tb;
reg clk=0,reset=1,valid,first,last;
reg [7:0] x;
reg [23:0] weights;
wire result;
wire [59:0] sums;
dot dut(clk,reset,valid,first,last,x,weights,result,sums);
reg [31:0] inputs[0:BEATS-1];
reg [59:0] expected[0:BEATS/4-1];
reg [31:0] ax;
reg [23:0] bw;
reg [55:0] pp;
reg [59:0] ss;
reg [3:0] ee;
integer i,f,tx=0,tw=0,tp=0,ts=0,te=0,taken=0;
initial begin
    $readmemh("inputs.hex",inputs);
    $readmemh("sums.hex",expected);
    #1 clk=1; #1 clk=0; reset=0;
    for(i=0;i<BEATS+2;i=i+1) begin
        valid=i<BEATS; first=i%4==0; last=i%4==3;
        {weights,x}=valid ? inputs[i] : 0;
        ax=dut.xbus; bw=dut.wbus; pp=dut.pbus; ss=sums; ee=dut.enables;
        #1 clk=1; #1 clk=0;
        if((^{dut.xbus,dut.wbus,dut.pbus,sums,dut.enables})===1'bx) $fatal(1,"unknown");
        if(result!==(i>=5 && (i-5)%4==0)) $fatal(1,"valid %d",i);
        if(result && sums!==expected[(i-5)/4]) $fatal(1,"sum %d",i);
        ax=ax^dut.xbus; bw=bw^dut.wbus; pp=pp^dut.pbus; ss=ss^sums; ee=ee^dut.enables;
        tx=tx+$countones(ax); tw=tw+$countones(bw); tp=tp+$countones(pp);
        ts=ts+$countones(ss); te=te+$countones(ee); taken=taken+$countones(dut.enables);
    end
    f=$fopen("counts","w");
    $fdisplay(f,"%d %d %d %d %d %d",taken,tx,tw,tp,ts,te);
    $fclose(f);
end
endmodule
"""


def operands(dec,rows,block,count=64):
    w,masks=pack(dec)
    y=capture(dec,rows,block)[:count]
    x,v,_,_=project(dec,'base',y,w,masks)
    q=dec.data[3].long()
    assert x.abs().max()<=127 and q.abs().max()<=31
    sums=(x.view(-1,24,1,4)*q).sum(-1)
    assert T.equal(((sums*dec.data[4].view(1,24,1)+256)>>9).flatten(1),v)
    return x.long().view(-1,24,4).numpy(),q.numpy(),sums.numpy()


def streams(x,q,order=None):
    if order is None:
        order=np.tile(np.arange(4),(24,1))
    a=np.take_along_axis(x,order[None,:,:],axis=-1)
    b=np.take_along_axis(q,order[:,None,:],axis=-1)
    return (np.repeat(a[:,:,None,:],4,axis=2).reshape(-1),
            np.tile(b.reshape(24,4,4,4).swapaxes(-1,-2).reshape(-1,4),(len(x),1)))


def check(path,x,q,sums,order,modes):
    a,b=streams(x,q,order)
    words=(a&255)+(((b&63)<<(8+6*np.arange(4))).sum(1))
    expected=((sums.reshape(-1,4)&32767)<<(15*np.arange(4))).sum(1)
    np.savetxt(path/'inputs.hex',words,fmt='%08x')
    np.savetxt(path/'sums.hex',expected,fmt='%015x')
    for mode in modes:
        simulate(path,design(mode),TB.replace('BEATS',str(len(a))))
        stats=list(map(int,(path/'counts').read_text().split()))
        active=np.ones_like(b,dtype=bool)
        if mode in ('input','both'):
            active&=a[:,None]!=0
        if mode in ('weight','both'):
            active&=b!=0
        assert active.sum()==stats[0]
        yield mode,len(a),*stats


@T.inference_mode()
def main(api,path):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('seed block mode beats taken x_bits w_bits product_bits acc_bits enable_bits'.split())
        for seed in (116,117,118):
            dec=Decoder(api,seed)
            for block in (0,2):
                data=operands(dec,rows,block)
                for r in check(path,*data,None,MODES):
                    wr.writerow([seed,block,*r])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp),Path(tmp))
