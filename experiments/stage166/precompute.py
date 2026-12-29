"""Move static multiplication to table fill, paying twice the RAM width."""
from pathlib import Path
import csv
import sys
import tempfile
import subprocess
import json
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage165'))
from engine import T,read_head,products,data,verify,place


def rtl(mult):
    b = max(mult).bit_length()
    lut = '\n'.join(f"5'd{i}: scale = {v};" for i,v in enumerate(mult))
    memories = []
    for j in (0,1):
        for part in (0,1):
            memories.append(f"""SB_RAM40_4K mem{j}_{part}(.RCLK(clk),.RCLKE(1'b1),.RE(!wr),
.RADDR({{3'b0,addr[7:0]}}),.RDATA(q{j}[{part*16} +: 16]),.WCLK(clk),.WCLKE(1'b1),
.WE(write && wa[8]==1'b{j}),.WADDR({{3'b0,wa[7:0]}}),
.WDATA(scaled[{part*16} +: 16]),.MASK(16'b0));""")
    return f"""module top(input clk,we,input [8:0] address,input [14:0] din,
output reg signed [{b+19}:0] result);
reg [8:0] addr,wa;
reg signed [14:0] d;
reg wr,write,valid,first,bank;
reg signed [{b}:0] scale;
reg signed [31:0] scaled;
wire [31:0] q0,q1;
always @* begin
  case (addr[8:4])
{lut}
  default: scale = 0;
  endcase
end
always @(posedge clk) begin
  addr <= address; d <= din; wr <= we;
  wa <= addr; write <= wr; scaled <= d * scale;
  first <= addr[8:4]==0; bank <= addr[8]; valid <= !wr;
end
{''.join(memories)}
wire signed [{b+14}:0] value = bank ? q1[{b+14}:0] : q0[{b+14}:0];
always @(posedge clk) if (valid) result <= first ? value : result + value;
endmodule
"""


def main():
    q,s,ids = read_head()
    table = products(next(data())[1][:1],q,s,'token')[0][:,0]
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits seed ram cells MHz'.split())
        for bits in (6,8,10,12):
            mult = ((s/s.max())*((1<<bits)-1)).round().int().flatten().tolist()
            (path/'design.v').write_text(rtl(mult))
            verify(path,table,ids,mult,0)
            script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for seed in (1,2,3):
                cells,mhz = place(path,seed)
                ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
                assert ram==4
                out.writerow([bits,seed,ram,cells,mhz])
                f.flush()


if __name__=='__main__':
    main()
