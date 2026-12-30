"""Integrate the tagged successor RAM with either the base or corrected head."""
from pathlib import Path
import sys
import subprocess
import tempfile
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
for n in (211,215):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from lut_bank import encode,build,route
from joint import T,hexfile,unique
from projection import data,features,inputs,packed,score,read
from integrated import connected,program
from history import trace


def main(mode):
    assert mode in ('base','direct')
    _,_,docs = features()
    x,t = docs[0][1][:95],docs[0][2][:95]
    alt,_ = trace(t,2,256)
    c,index = read(117,128,4,188)
    _,q,s = packed(c,index)
    _,m,v,_ = inputs(x,q,s)
    z = score(v,index)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        if mode=='base':
            codes,inv,*_ = unique(index[:21])
            words = program(codes,inv)
            hexfile(path,'program.hex',T.tensor(words),13)
            src = connected(path,q,m,words)
            cycles = T.full((95,),len(words)+392)
            winner = z.argmax(1)
        else:
            src,cycles,_ = build(path,'direct',encoder=lambda a:encode(a,'lut4'),vectors=x)
            winner = T.tensor([int(v,16) for v in (path/'winner.hex').read_text().split()])
        src = src.replace('module top(','module model(')+(ROOT.parent/'stage216/cache.v').read_text()+"""
module top(input clk,start,first,input [10:0] observed,input [31:0] x,
           output [10:0] winner,output done);
wire [10:0] base,suggestion;
wire hit;
model head(clk,start,x,base,done);
cache memo(clk,start,first,observed,hit,suggestion);
assign winner = hit ? suggestion : base;
endmodule
"""
        act = (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
        packed_x = [sum((val&255)<<(8*i) for i,val in enumerate(row)) for row in act.reshape(-1,4).tolist()]
        (path/'x.hex').write_text(''.join(f'{w:x}\n' for w in packed_x))
        final = T.where(alt>=0,alt,winner)
        for name,seq in [('tokens',t),('best',winner),('final',final),('cycles',cycles)]:
            hexfile(path,name,seq,16)
        tb = """module tb;
reg clk=0,start,first;
reg [10:0] observed;
reg [31:0] x,words[0:2279];
reg [15:0] tokens[0:94],best[0:94],final_id[0:94],cycles[0:94];
wire [10:0] winner;
wire done;
integer i,j;
top dut(clk,start,first,observed,x,winner,done);
initial begin
  $readmemh("x.hex",words); $readmemh("tokens",tokens); $readmemh("best",best);
  $readmemh("final",final_id); $readmemh("cycles",cycles);
  for(i=0;i<95;i=i+1) begin
    first=i==0; observed=first ? 0 : tokens[i-1];
    for(j=0;j<cycles[i];j=j+1) begin
      start=j==0; x=j<384 ? words[24*i+j/16] : 0;
      #1 clk=1; #1 clk=0;
      if(done!==(j==cycles[i]-1)) $fatal(1,"done %d %d",i,j);
    end
    if(dut.base!==best[i] || winner!==final_id[i]) $fatal(1,"winner %d",i);
  end
end endmodule"""
        (path/'design.v').write_text(src)
        (path/'tb.v').write_text(tb)
        lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
        subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb','-o','sim',
                        'design.v',str(lib),'tb.v'],cwd=path,check=True)
        subprocess.run(['vvp','sim'],cwd=path,check=True)
        route(path,ROOT,mode,'top',[len(t),int(cycles.sum()),int((alt>=0).sum()),
                                   int((winner==t).sum()),int((final==t).sum())])


if __name__=='__main__':
    main(sys.argv[1])
