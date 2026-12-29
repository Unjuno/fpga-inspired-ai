"""Read different feature groups in parallel without RAM replication."""
import csv
import json
import sys
import tempfile
import subprocess
from importlib.util import find_spec
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage165'))
from engine import T,read_head,products,data,place


def design(mult,lanes):
    assert 24%lanes==0 and 2<=lanes<=8
    assignments = '\n'.join(f"5'd{i}: begin scale={m}; bank={i%lanes}; slot={i//lanes}; end"
                              for i,m in enumerate(mult))
    lines = [f"""module top(input clk,we,input [4:0] group_id,input [{4*lanes-1}:0] ids,
input [14:0] din,output reg signed [20:0] result);
reg [4:0] g;
reg [{4*lanes-1}:0] r;
reg signed [14:0] d;
reg signed [10:0] scale;
reg [2:0] bank,wb;
reg [3:0] slot;
reg [7:0] wa;
reg signed [24:0] scaled;
reg wr,write,first,valid;
always @* case (g)
{assignments}
default: begin scale=0; bank=0; slot=0; end
endcase
always @(posedge clk) begin
  g <= group_id; r <= ids; d <= din; wr <= we;
  wb <= bank; wa <= {{slot,r[3:0]}}; write <= wr; scaled <= d*scale;
  first <= g==0; valid <= !wr;
end
wire [15:0] rounded = (scaled >>> 9) + $signed({{1'b0,scaled[8]}});"""]
    for j in range(lanes):
        lines.append(f"""wire signed [15:0] q{j};
SB_RAM40_4K ram{j}(.RCLK(clk),.RCLKE(1'b1),.RE(!wr),
.RADDR({{3'b0,g[3:0],r[{4*j} +: 4]}}),.RDATA(q{j}),.WCLK(clk),.WCLKE(1'b1),
.WE(write && wb=={j}),.WADDR({{3'b0,wa}}),.WDATA(rounded),.MASK(16'b0));
reg signed [20:0] acc{j};
always @(posedge clk) if(valid) acc{j} <= first ? q{j} : acc{j}+q{j};""")
    terms = [f'acc{j}' for j in range(lanes)]
    while len(terms)>1:
        terms = [f'({a}+{b})' for a,b in zip(terms[::2],terms[1::2])] + (terms[-1:] if len(terms)%2 else [])
    lines.append(f'always @(posedge clk) result <= {terms[0]};\nendmodule')
    return '\n'.join(lines)


def verify(path,table,ids,mult,lanes):
    slots = 24//lanes
    total = (((table.long()*T.tensor(mult)[:,None]+256)>>9).gather(1,ids)).sum(0)
    packed = (ids.T.reshape(-1,lanes)<<(4*T.arange(lanes))).sum(1)
    for name,seq,mask in [('data',table.flatten(),32767),('ids',packed,(1<<(4*lanes))-1),
                          ('expected',total,(1<<21)-1)]:
        (path/f'{name}.hex').write_text(''.join(f'{v&mask:x}\n' for v in seq.tolist()))
    tb = f"""module tb;
reg clk=0,we=0;
reg [4:0] g;
reg [{4*lanes-1}:0] ids,stream[0:{len(packed)-1}];
reg [14:0] din,data[0:383];
wire [20:0] result;
reg [20:0] expected[0:2047];
integer i;
top dut(clk,we,g,ids,din,result);
initial begin
  $readmemh("data.hex",data);
  $readmemh("ids.hex",stream);
  $readmemh("expected.hex",expected);
  we=1;
  for(i=0;i<384;i=i+1) begin
    g=i/16; ids=i%16; din=data[i]; #1 clk=1; #1 clk=0;
  end
  we=0;
  for(i=0;i<{len(packed)+3};i=i+1) begin
    g=i%{slots}; ids=i<{len(packed)} ? stream[i] : 0; #1 clk=1; #1 clk=0;
    if(i>={slots+2} && (i-3)%{slots}=={slots-1})
      if(result !== expected[(i-3)/{slots}]) $fatal(1,"cycle %d",i);
  end
end endmodule"""
    (path/'tb.v').write_text(tb)
    lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                    '-o','sim','design.v',str(lib),'tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    q,s,ids = read_head()
    table = products(next(data())[1][:1],q,s,'token')[0][:,0]
    mult = ((s/s.max())*1023).round().int().flatten().tolist()
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('lanes cycles seed ram cells MHz'.split())
        for lanes in (2,3,4,6,8):
            (path/'design.v').write_text(design(mult,lanes))
            verify(path,table,ids,mult,lanes)
            script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for seed in (1,2,3):
                cells,mhz = place(path,seed)
                ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
                assert ram==lanes
                out.writerow([lanes,384+49152//lanes+3,seed,ram,cells,mhz])
                f.flush()


if __name__=='__main__':
    main()
