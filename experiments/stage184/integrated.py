"""Drive the Stage 180 score engine with the four-lane Stage 183 front end."""
from pathlib import Path
import sys
import tempfile
import subprocess
import json
import csv
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage183'))
from mac import design,T,features,layout,inputs,place
from stream import rtl,program,score


def connected(path,q,m,words):
    mac = design(path,q,4).replace('module top','module products')
    head = rtl(m.flatten().tolist(),len(words)).replace('module top','module head')
    return mac+head+"""
module top(input clk,start,input [31:0] x,output [10:0] winner,output done);
reg [8:0] count;
wire [8:0] addr = start ? 0 : count;
wire [14:0] product;
wire valid;
always @(posedge clk)
  if(start) count <= 1;
  else if(count<387) count <= count+1;
products front(clk,{2'b00,addr},x,valid,product);
head back(clk,addr<387,addr<3 ? 9'd0 : addr-9'd3,product,winner,done);
endmodule
"""


def verify(path,x,values,words):
    a = (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
    data = [sum((v&255)<<(8*j) for j,v in enumerate(row)) for row in a.reshape(-1,4).tolist()]
    for name,seq,mask in [('program',words,4095),('data',data,2**32-1),
                          ('expected',values.flatten().tolist(),(1<<21)-1),('best',values.argmax(1).tolist(),2047)]:
        (path/f'{name}.hex').write_text(''.join(f'{v&mask:x}\n' for v in seq))
    n = len(x)
    tb = f"""module tb;
reg clk=0,start;
reg [31:0] x,data[0:{24*n-1}];
reg [20:0] expected[0:{2048*n-1}];
reg [10:0] best[0:{n-1}];
wire [10:0] winner;
wire done;
integer i,j;
reg [2047:0] seen;
top dut(clk,start,x,winner,done);
initial begin
  $readmemh("data.hex",data);
  $readmemh("expected.hex",expected);
  $readmemh("best.hex",best);
  for(j=0;j<{n};j=j+1) begin
    seen=0;
    for(i=0;i<{len(words)+392};i=i+1) begin
      start=i==0;
      x=i<384 ? data[24*j+i/16] : 0;
      if(i>=387 && dut.back.valid[3]) begin
        if(seen[dut.back.id3] || dut.back.score !== expected[j*2048+dut.back.id3])
          $fatal(1,"score %d %d",j,i);
        seen[dut.back.id3]=1;
      end
      #1 clk=1; #1 clk=0;
      if(done !== (i=={len(words)+391})) $fatal(1,"valid %d",i);
    end
    if(( &seen ) !== 1 || winner !== best[j]) $fatal(1,"winner %d",j);
  end
end endmodule"""
    (path/'tb.v').write_text(tb)
    lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                    '-o','sim','design.v',str(lib),'tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    _,_,test = features()
    x = T.cat([doc[1][:1] for doc in test]+[T.zeros(1,96),T.ones(1,96),-T.ones(1,96)])
    _,ids,q,s,codes,inverse,*_ = layout(117)
    words = program(codes,inverse)
    _,m,rounded,_ = inputs(x,q,s)
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed vectors cycles route ram cells MHz'.split())
        (path/'design.v').write_text(connected(path,q,m,words))
        verify(path,x,score(rounded,ids),words)
        script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
        subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
        for route in (1,2,3):
            cells,mhz = place(path,route)
            ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
            out.writerow([117,len(x),392+len(words),route,ram,cells,mhz])
            f.flush()


if __name__=='__main__':
    main()
