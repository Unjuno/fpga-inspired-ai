"""Share one input serializer and stream groups of outputs over eight cycles."""
import csv
import json
import sys
import subprocess
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage134'))
from distributed import design,vectors,place


def build(rows,lanes,group=4):
    size = 16*len(rows)
    width = 16*lanes
    assert len(rows)%lanes==0 and len(rows)<=8*lanes
    cores = [design(w,group,1).replace('module top',f'module dot{i}') for i,w in enumerate(rows)]
    links = [f'dot{i} unit{i}(clk,first,plane,dots[{16*i} +: 16]);' for i in range(len(rows))]
    return '\n'.join(cores)+f"""
module top(input clk,load,input [127:0] data,output [{width-1}:0] result);
reg [127:0] buffer;
reg [10:0] delay;
wire first = delay[0];
wire [15:0] plane;
wire [{size-1}:0] dots;
reg [{size-1}:0] queue;
genvar i;
generate for (i=0;i<16;i=i+1) begin
  assign plane[i] = buffer[8*i+7];
end endgenerate
always @(posedge clk) begin
  buffer <= load ? data : buffer << 1;
  delay <= {{delay[9:0],load}};
  queue <= delay[10] ? dots : queue >> {width};
end
assign result = queue[{width-1}:0];
""" + '\n'.join(links)+'\nendmodule\n'


def verify(path,rows,lanes):
    width = lanes*16
    tb = [f"""module tb;
reg clk=0,load=0;
reg [127:0] data;
wire [{width-1}:0] result;
top dut(clk,load,data,result);
initial begin"""]
    expected = {}
    for j,x in enumerate(list(vectors())+[[0]*16]*2):
        dots = [sum(a*b for a,b in zip(x,w)) for w in rows]
        for k in range(0,len(dots),lanes):
            expected[8*j+11+k//lanes] = sum((v%65536)<<(16*i) for i,v in enumerate(dots[k:k+lanes]))
        val = sum((v%256)<<(8*k) for k,v in enumerate(x))
        tb.append(f"data=128'h{val:x};")
        for t in range(8):
            tb.append(f'load={int(t==0)}; #1 clk=1; #1 clk=0;')
            cycle = j*8+t
            if cycle in expected:
                tb.append(f"""if (result !== {width}'h{expected[cycle]:x}) $fatal(1,"cycle {cycle}");""")
    (path/'tb.v').write_text('\n'.join(tb+['end endmodule']))
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def run(folder,jobs,builder=build):
    weights = json.loads((ROOT/'weights.json').read_text())
    with tempfile.TemporaryDirectory() as tmp,(folder/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('rows lanes mode seed cells MHz'.split())
        for count,lanes,mode in jobs:
            rows = weights[:count]
            (path/'design.v').write_text(builder(rows,lanes,mode))
            verify(path,rows,lanes)
            script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for seed in (1,2,3):
                out.writerow([count,lanes,mode,seed,*place(path,seed)])
                f.flush()


if __name__=='__main__':
    run(ROOT,[(n,max(1,n//8),4) for n in (1,2,4,8,16,32)])
