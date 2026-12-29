"""On-chip assignment stream and integer top-one reduction over unique codes."""
from pathlib import Path
import csv
import json
import sys
import subprocess
import tempfile
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
for n in (172,175):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from dedup import T,features,load,packed,inputs,unique
from stripe import design,place


def build(mult,n):
    core = design(mult,4).replace('module top','module core')
    return core+f"""
module top(input clk, we, input [8:0] wa, input [14:0] din,
output reg [10:0] winner,output reg done);
(* ram_style="block" *) reg [15:0] codes [0:{6*n-1}];
(* ram_style="block" *) reg [10:0] reps [0:{n-1}];
initial begin
  $readmemh("codes.hex",codes);
  $readmemh("reps.hex",reps);
end
reg [13:0] addr;
reg [2:0] slot;
reg [15:0] word_in;
reg [4:0] group_in;
reg [14:0] data_in;
reg write;
reg [4:0] valid;
reg [10:0] row,best;
reg signed [20:0] peak;
wire signed [20:0] score;
reg finish;
core dut(clk,write,group_in,word_in,data_in,score);
always @(posedge clk) begin
  write <= we;
  data_in <= din;
  group_in <= we ? wa[8:4] : {{2'b00,slot}};
  word_in <= we ? {{12'b0,wa[3:0]}} : codes[addr];
  winner <= reps[best];
  done <= finish;
  finish <= 0;
  if (we) begin
    addr <= 0; slot <= 0; valid <= 0; row <= 0; best <= 0; done <= 0;
  end else begin
    valid <= {{valid[3:0],slot==5 && addr<{6*n}}};
    if (addr<{6*n}) begin
      addr <= addr+1;
      slot <= slot==5 ? 0 : slot+1;
    end
    if (valid[4]) begin
      if (row==0 || score>peak) begin peak <= score; best <= row; end
      finish <= row=={n-1};
      row <= row+1;
    end
  end
end
endmodule
"""


def write_hex(path,name,seq):
    (path/f'{name}.hex').write_text(''.join(f'{v:x}\n' for v in seq.tolist()))


def verify(path,n,expected,winners):
    width = len(winners)
    write_hex(path,'expected',expected.flatten()&0x1fffff)
    write_hex(path,'winners',winners)
    tb = f"""module tb;
reg clk=0,we=0;
reg [8:0] wa;
reg [14:0] din,products[0:{384*width-1}];
reg [20:0] expected[0:{n*width-1}];
reg [10:0] winners[0:{width-1}];
wire [10:0] winner;
wire done;
integer i,j;
top dut(clk,we,wa,din,winner,done);
initial begin
  $readmemh("products.hex",products);
  $readmemh("expected.hex",expected);
  $readmemh("winners.hex",winners);
  for(j=0;j<{width};j=j+1) begin
    we=1;
    for(i=0;i<384;i=i+1) begin
      wa=i; din=products[384*j+i]; #1 clk=1; #1 clk=0;
    end
    we=0;
    for(i=0;i<{6*n+6};i=i+1) begin
      #1 clk=1; #1 clk=0;
      if(i>=9 && i%6==3 && i<{6*n+4})
        if(dut.score !== expected[{n}*j+(i-9)/6]) $fatal(1,"score %d %d",j,i);
      if(done !== (i=={6*n+5})) $fatal(1,"valid %d",i);
    end
    if(winner !== winners[j]) $fatal(1,"winner %d",j);
  end
end endmodule"""
    (path/'tb.v').write_text(tb)
    lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                    '-o','sim','design.v',str(lib),'tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    _,_,test = features()
    x = T.cat([test[j][1][:1] for j in (0,1,6,15)])
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed warm classes cycles route ram cells MHz'.split())
        for seed,warm in ((117,0),(117,4),(116,4)):
            c,ids = load(seed,warm)
            _,q,s = packed(c,ids)
            codes,_,first,_ = unique(ids)
            n = len(first)
            table,m,rounded,_ = inputs(x,q,s)
            values = rounded.gather(2,ids[:,None,:].expand(-1,len(x),-1)).sum(0)
            write_hex(path,'products',table.transpose(0,1).flatten()&32767)
            write_hex(path,'codes',(codes.T.reshape(-1,4)<<(4*T.arange(4))).sum(1))
            write_hex(path,'reps',first)
            (path/'design.v').write_text(build(m.flatten().tolist(),n))
            verify(path,n,values[:,first],values.argmax(1))
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for route in (1,2,3):
                cells,mhz = place(path,route)
                ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
                out.writerow([seed,warm,n,384+6*n+6,route,ram,cells,mhz])
                f.flush()


if __name__=='__main__':
    main()
