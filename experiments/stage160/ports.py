"""Compare multi-reader product tables using LUTs or replicated iCE40 RAM."""
import csv
import json
import random
import re
from pathlib import Path
from importlib.util import find_spec
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage59'))
from route import place


def design(k,ports,mode):
    a = k.bit_length()-1
    lines = [f"""module top(input clk,we,input [{a-1}:0] wa,input [14:0] data,
input [{a*ports-1}:0] address,output reg [{15*ports-1}:0] result);
reg [{a*ports-1}:0] r;
reg [{a-1}:0] w;
reg [14:0] d;
reg en;
always @(posedge clk) begin r<=address; w<=wa; d<=data; en<=we; end"""]
    if mode=='logic':
        lines.append(f'reg [14:0] mem [0:{k-1}];\nalways @(posedge clk) if (en) mem[w] <= d;')
    for j in range(ports):
        addr = f'r[{a*j} +: {a}]'
        if mode=='logic':
            lines.append(f'reg [14:0] q{j}; always @(posedge clk) q{j} <= mem[{addr}];')
        else:
            lines.append(f"""wire [15:0] q{j};
SB_RAM40_4K ram{j}(.RCLK(clk),.RCLKE(1'b1),.RE(!en),
.RADDR({{{11-a}'b0,{addr}}}),.RDATA(q{j}),.WCLK(clk),.WCLKE(1'b1),
.WE(en),.WADDR({{{11-a}'b0,w}}),.WDATA({{1'b0,d}}),.MASK(16'b0));""")
        lines.append(f'always @(posedge clk) result[{15*j} +: 15] <= q{j}[14:0];')
    return '\n'.join(lines+['endmodule'])


def verify(path,k,ports):
    rng = random.Random(160)
    a = k.bit_length()-1
    tb = [f"""module tb;
reg clk=0,we=0;
reg [{a-1}:0] wa;
reg [14:0] data;
reg [{a*ports-1}:0] address;
wire [{15*ports-1}:0] result;
top dut(clk,we,wa,data,address,result);
initial begin"""]
    for run in range(3):
        values = [rng.randrange(32768) for _ in range(k)]
        values[:2] = [0,32767]
        for j,v in enumerate(values):
            tb.append(f'we=1; wa={j}; data={v}; #1 clk=1; #1 clk=0;')
        expected = []
        for i in range(k+130):
            indices = [i if i<k else rng.randrange(k) for _ in range(ports)]
            x = sum(idx<<(a*j) for j,idx in enumerate(indices))
            expected.append(sum(values[idx]<<(15*j) for j,idx in enumerate(indices)))
            tb.append(f"we=0; address={ports*a}'h{x:x}; #1 clk=1; #1 clk=0;")
            if i>=2:
                tb.append(f"""if (result !== {15*ports}'h{expected[i-2]:x}) $fatal(1,"read {run} {i}");""")
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb','-o','sim',
                    'design.v',str(lib),'tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def capacity(path,k,ports,mode):
    args = ['yowasp-nextpnr-ice40','--hx8k','--package','ct256','--json','net.json',
            '--pack-only','--pcf-allow-unconstrained']
    log = subprocess.run(args,cwd=path,check=True,capture_output=True,text=True)
    match = re.search(r'ICESTORM_LC:\s+(\d+)/\s*(\d+)',log.stderr+log.stdout)
    used,available = map(int,match.groups())
    if used<=available:
        return True
    (ROOT/'overflow.csv').write_text(f'k,ports,mode,cells,available\n{k},{ports},{mode},{used},{available}\n')
    return False


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('k ports mode seed ram cells MHz'.split())
        for k in (16,64):
            for ports in (1,2,4,8):
                for mode in ('ram','logic'):
                    (path/'design.v').write_text(design(k,ports,mode))
                    verify(path,k,ports)
                    script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
                    subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                    if not capacity(path,k,ports,mode):
                        continue
                    for seed in (1,2,3):
                        cells,mhz = place(path,seed)
                        report = json.loads((path/'report.json').read_text())
                        ram = report['utilization']['ICESTORM_RAM']['used']
                        assert ram==(ports if mode=='ram' else 0)
                        out.writerow([k,ports,mode,seed,ram,cells,mhz])
                        f.flush()


if __name__=='__main__':
    main()
