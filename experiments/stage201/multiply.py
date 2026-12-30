"""Add registered signed operands, with optional product register."""
from pathlib import Path
import csv
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage200'))
from lane_bench import samples,verify,place
from lane_report import report

MODES = ['full1','compare1','full2','compare2']


def design(check,delay):
    src = (ROOT.parent/'stage200/lane.v').read_text()
    src = src.replace('input signed [43:0] term, bound,','''input signed [32:0] p, input signed [7:0] w,
           input signed [43:0] limit,''')
    extra = '''reg signed [32:0] x;
reg signed [7:0] weight;
reg signed [43:0] lim;
always @(posedge clk) begin
  x <= p;
  weight <= w;
  lim <= limit;
end
'''
    if delay==1:
        extra += '''wire signed [40:0] term = x*weight;
wire signed [43:0] bound = lim;
'''
    else:
        extra += '''reg signed [40:0] term;
reg signed [43:0] bound;
always @(posedge clk) begin
  term <= x*weight;
  bound <= lim;
end
'''
    src = src.replace('reg signed [43:0] acc;',extra+'reg [1:0] fill;\nreg signed [43:0] acc;')
    src = src.replace('col <= 0;',f'col <= 0; fill <= {delay};')
    src = src.replace('end else if(!done)', 'end else if(fill!=0) fill <= fill-1;\n  else if(!done)')
    return src.replace('STOP_RULE',"1'b0" if check=='full' else 'acc < bound')


def run(mode):
    assert mode in MODES
    check,delay = mode[:-1],int(mode[-1])
    with tempfile.TemporaryDirectory() as tmp,(ROOT/f'rows_{mode}.csv').open('w') as f:
        path = Path(tmp)
        (path/'design.v').write_text(design(check,delay))
        stats = [(name,verify(path,g,t,u,check,ops,delay)) for name,g,t,u,ops in samples(True)]
        subprocess.run(['yowasp-yosys','-q','-p','read_verilog design.v; synth_ice40 -top top -json net.json'],cwd=path,check=True)
        out = csv.writer(f,lineterminator='\n')
        for route in (1,2,3):
            cells,mhz = place(path,route)
            for method,values in stats:
                out.writerow([mode,method,route,cells,mhz,*values])
            f.flush()


if __name__=='__main__':
    if len(sys.argv)>1:
        run(sys.argv[1])
    else:
        report(ROOT,MODES)
