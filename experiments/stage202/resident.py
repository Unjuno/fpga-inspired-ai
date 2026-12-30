"""Store 434 rows on chip and assemble suffix thresholds in reverse order."""
from pathlib import Path
import sys
import csv
import json
import subprocess
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage201'))
from multiply import design,samples,place
from lane_bench import T,hexfile


def build(path,qa,mode):
    lane = design(mode,2).replace('module top','module lane')
    hexfile(path,'coeff.hex',qa,8)
    cases = []
    for j,col in enumerate(qa.T):
        cases.append(f"{j}: extreme = projection[32] ? 8'h{int(col.min())&255:x} : 8'h{int(col.max())&255:x};")
    return lane+(ROOT/'bank.v').read_text().replace('EXTREMA','\n    '.join(cases))


def test(path,gap,terms,upper,proj,mode,extra=2):
    margin = (gap<<16)[:,:,None]+T.cat([T.zeros_like(terms[:,:,:1]),terms.cumsum(2)],2)
    remain = upper.flip(1).cumsum(1).flip(1)[:,None,:]
    stop = margin[:,:,:12]+remain<0
    if mode.startswith("high"):
        shift = 44-int(mode[4:].split('_')[0])
        stop = (margin[:,:,:12]>>shift)<((-remain)>>shift)
    if mode=='full':
        stop.zero_()
        extra = 0
    cutoff = T.where(stop,T.arange(12),12).amin(2)
    assert not ((cutoff<12)&(margin[:,:,12]>=0)).any()
    hexfile(path,'projection',proj,33)
    hexfile(path,'gaps',gap,22)
    hexfile(path,'ref',margin[:,:,12],44)
    hexfile(path,'stop',cutoff,5)
    n = gap.numel()
    (path/'tb.v').write_text(f"""module tb;
reg clk=0,start=0,load=0;
reg [3:0] slot;
reg [32:0] projection,projections[0:{proj.numel()-1}];
reg [21:0] gap,gaps[0:{n-1}];
reg [8:0] row;
reg [43:0] expected[0:{n-1}];
reg [3:0] stops[0:{n-1}];
wire done,rejected;
wire [43:0] score;
integer i,j,k;
top dut(clk,start,load,slot,projection,gap,row,done,rejected,score);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("projection",projections); $readmemh("gaps",gaps);
  $readmemh("ref",expected); $readmemh("stop",stops);
  for(k=0;k<{len(gap)};k=k+1) begin
    load=1;
    for(j=11;j>=0;j=j-1) begin
      slot=j; projection=projections[12*k+j]; tick;
    end
    load=0; repeat({extra}) tick;
    for(i=434*k;i<434*(k+1);i=i+1) begin
      row=i%434; start=1; gap=gaps[i]; tick;
      if(done!==0) $fatal(1,"start");
      start=0;
      for(j=0;j<14 && !done;j=j+1) begin
        tick;
        if(done!==(j==13 || j==stops[i]+2)) $fatal(1,"done %d %d",i,j);
      end
      if(rejected!==(stops[i]<12)) $fatal(1,"reject %d",i);
      if(!rejected && score!==expected[i]) $fatal(1,"score %d",i);
    end
  end
end endmodule""")
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)
    cycles = 12+extra+(3+cutoff+(cutoff<12).long()).sum(1)
    return [int(cycles[:24].sum()),int(cycles[24:48].sum()),int(cycles[48]),int((cutoff<12).sum())]


def run(root,method,mode,builder=build,extra=2):
    _,gap,terms,upper,(proj,qa) = next(r for r in samples(True) if r[0]==method)
    with tempfile.TemporaryDirectory() as tmp,(root/f'rows_{method}_{mode}.csv').open('w') as f:
        path = Path(tmp)
        (path/'design.v').write_text(builder(path,qa,mode))
        stats = test(path,gap,terms,upper,proj,mode,extra)
        subprocess.run(['yowasp-yosys','-q','-p','read_verilog design.v; synth_ice40 -top top -json net.json'],cwd=path,check=True)
        out = csv.writer(f,lineterminator='\n')
        for route in (1,2,3):
            cells,mhz = place(path,route)
            ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
            out.writerow([mode,method,route,cells,ram,mhz,*stats])
            f.flush()


if __name__=='__main__':
    run(ROOT,*sys.argv[1:])
