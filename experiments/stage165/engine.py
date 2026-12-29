"""Stream 24 grouped requests through two iCE40 RAMs and an integer MAC."""
import csv
import sys
import json
import subprocess
import tempfile
from importlib.util import find_spec
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for n in (59,161):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from integer import T,read_head,products
from predict import data
from route import place


def rtl(mult,pipe):
    b = max(mult).bit_length()
    lut = '\n'.join(f"5'd{i}: factor = {v};" for i,v in enumerate(mult))
    memories = []
    for j in (0,1):
        memories.append(f"""wire [15:0] q{j};
SB_RAM40_4K mem{j}(.RCLK(clk),.RCLKE(1'b1),.RE(!wr),
.RADDR({{3'b0,addr[7:0]}}),.RDATA(q{j}),.WCLK(clk),.WCLKE(1'b1),
.WE(wr && addr[8]==1'b{j}),.WADDR({{3'b0,addr[7:0]}}),
.WDATA({{1'b0,d}}),.MASK(16'b0));""")
    middle = f"""reg signed [{b+14}:0] value;
reg start,active;
always @(posedge clk) begin
  value <= product; start <= first; active <= valid;
end""" if pipe else f"""wire signed [{b+14}:0] value = product;
wire start = first;
wire active = valid;"""
    return f"""module top(input clk,we,input [8:0] address,input [14:0] din,
output reg signed [{b+19}:0] result);
reg [8:0] addr;
reg [14:0] d;
reg wr,valid,first,bank;
reg signed [{b}:0] factor,scale;
always @* begin
  case (addr[8:4])
{lut}
  default: factor = 0;
  endcase
end
always @(posedge clk) begin
  addr <= address; d <= din; wr <= we;
  first <= addr[8:4]==0; bank <= addr[8]; valid <= !wr;
  scale <= factor;
end
{''.join(memories)}
wire signed [14:0] term = bank ? q1[14:0] : q0[14:0];
wire signed [{b+14}:0] product = term * scale;
{middle}
always @(posedge clk) if (active) result <= start ? value : result + value;
endmodule
"""


def verify(path,table,ids,mult,pipe,*,rounded=False):
    b = max(mult).bit_length()
    width = b+20
    weighted = table.long()*T.tensor(mult)[:,None]
    if rounded:
        weighted = (weighted+(1<<(b-2)))>>(b-1)
        width = 21
    total = weighted.gather(1,ids).sum(0)
    assert int(total.abs().max())<(1<<(width-1))
    addresses = (ids+16*T.arange(24)[:,None]).T.flatten().tolist()
    for name,seq,mask in [('data',table.flatten().tolist(),32767),('addresses',addresses,511),
                          ('expected',total.tolist(),(1<<width)-1)]:
        (path/f'{name}.hex').write_text(''.join(f'{v&mask:x}\n' for v in seq))
    tb = f"""module tb;
reg clk=0,we=0;
reg [8:0] addr,addresses[0:49151];
reg [14:0] din,data[0:383];
wire [{width-1}:0] result;
reg [{width-1}:0] expected[0:2047];
integer i;
top dut(clk,we,addr,din,result);
initial begin
  $readmemh("data.hex",data);
  $readmemh("addresses.hex",addresses);
  $readmemh("expected.hex",expected);
  we=1;
  for(i=0;i<384;i=i+1) begin
    addr=i; din=data[i]; #1 clk=1; #1 clk=0;
  end
  we=0;
  for(i=0;i<49152+{2+pipe};i=i+1) begin
    addr=i<49152 ? addresses[i] : 0; #1 clk=1; #1 clk=0;
    if(i>={25+pipe} && (i-{25+pipe})%24==0)
      if(result !== expected[(i-{25+pipe})/24]) $fatal(1,"cycle %d",i);
  end
end endmodule"""
    (path/'tb.v').write_text(tb)
    lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb','-o','sim',
                    'design.v',str(lib),'tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    q,s,ids = read_head()
    x = next(data())[1][:1]
    table = products(x,q,s,'token')[0][:,0]
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits pipe seed ram cells MHz'.split())
        for bits in (6,8,10,12):
            mult = ((s/s.max())*((1<<bits)-1)).round().int().flatten().tolist()
            for pipe in (0,1):
                (path/'design.v').write_text(rtl(mult,pipe))
                verify(path,table,ids,mult,pipe)
                script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
                subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                for seed in (1,2,3):
                    cells,mhz = place(path,seed)
                    ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
                    assert ram==2
                    out.writerow([bits,pipe,seed,ram,cells,mhz])
                    f.flush()


if __name__=='__main__':
    main()
