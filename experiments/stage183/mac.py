"""Time-multiplex 1, 2 or 4 multipliers across a group of 16 centers."""
from pathlib import Path
import sys
import tempfile
import subprocess
import json
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage180'))
from stream import T,features,layout,inputs,place


def design(path,q,k):
    depth = 1536//k
    steps = 4//k
    words = [sum((w&63)<<(6*j) for j,w in enumerate(row)) for row in q.reshape(-1,k).tolist()]
    (path/'weights.hex').write_text(''.join(f'{w:x}\n' for w in words))
    lanes = ''
    for j in range(k):
        lanes += f"""
reg signed [7:0] a{j};
reg signed [13:0] p{j};
always @(posedge clk) begin
  a{j} <= x[8*({k}*(addr%{steps})+{j})+:8];
  p{j} <= a{j}*$signed(w[{6*j}+:6]);
end
"""
    total = ' + '.join(f'p{j}' for j in range(k))
    return f"""module top(input clk,input [10:0] addr,input [31:0] x,
output reg valid,output reg signed [14:0] result);
(* ram_style="block" *) reg [{6*k-1}:0] rom [0:{depth-1}];
initial $readmemh("weights.hex",rom);
reg [{6*k-1}:0] w;
reg [1:0] first,last;
{lanes}
always @(posedge clk) begin
  w <= rom[addr];
  first <= {{first[0],addr%{steps}==0}};
  last <= {{last[0],addr%{steps}=={steps-1}}};
  valid <= last[1];
  result <= (first[1] ? 15'sd0 : result) + {total};
end
endmodule
"""


def verify(path,a,table,k):
    depth = 1536//k
    groups = a.reshape(-1,4).tolist()
    x = [sum((v&255)<<(8*j) for j,v in enumerate(row)) for row in groups]
    (path/'x.hex').write_text(''.join(f'{v:x}\n' for v in x))
    values = table.transpose(0,1).flatten().tolist()
    (path/'ref.hex').write_text(''.join(f'{v&32767:x}\n' for v in values))
    tb = f"""module tb;
reg clk=0;
reg [10:0] addr;
reg [31:0] x, data[0:{len(x)-1}];
reg [14:0] expected[0:{len(values)-1}];
wire valid;
wire [14:0] result;
integer i;
top dut(clk,addr,x,valid,result);
initial begin
  $readmemh("x.hex",data);
  $readmemh("ref.hex",expected);
  for(i=0;i<{len(x)*64//k+2};i=i+1) begin
    addr=i%{depth}; x=data[(i/{64//k})%{len(x)}];
    #1 clk=1; #1 clk=0;
    if(i>=2) begin
      if(valid !== ((i-2)%{4//k}=={4//k-1})) $fatal(1,"valid %d",i);
      if(valid && result !== expected[(i-2)/{4//k}]) $fatal(1,"score %d",i);
    end
  end
end endmodule"""
    (path/'tb.v').write_text(tb)
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    _,_,test = features()
    x = T.cat([doc[1][:4] for doc in test])
    x = T.cat([x,T.zeros(1,96),T.ones(1,96),-T.ones(1,96)])
    a = (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
    _,_,q,s,*_ = layout(117)
    table = inputs(x,q,s)[0]
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('lanes vectors cycles route ram cells MHz'.split())
        for k in (1,2,4):
            (path/'design.v').write_text(design(path,q,k))
            verify(path,a,table,k)
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for route in (1,2,3):
                cells,mhz = place(path,route)
                ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
                out.writerow([k,len(x),1536//k+2,route,ram,cells,mhz])
                f.flush()


if __name__=='__main__':
    main()
