"""Register-to-register timing estimates on an iCE40 HX8K."""
import csv
import json
import sys
import subprocess
import tempfile
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage57'))
import sized

WRAPPER = """
module top(input clk, input [127:0] data, output reg [15:0] result);
  reg [127:0] x;
  wire [15:0] y;
  dot core(.x(x),.y(y));
  always @(posedge clk) begin
    x <= data;
    result <= y;
  end
endmodule
"""


def place(path,seed):
    args = ['yowasp-nextpnr-ice40','--hx8k','--package','ct256',
            '--json','net.json','--report','report.json','--seed',str(seed),
            '--freq','50','--timing-allow-fail','--pcf-allow-unconstrained']
    subprocess.run(args,cwd=path,check=True)
    report = json.loads((path/'report.json').read_text())
    clocks = list(report['fmax'].values())
    assert len(clocks)==1 and clocks[0]['achieved']>0
    lc = report['utilization']['ICESTORM_LC']
    assert 0<lc['used']<=lc['available']
    return lc['used'],clocks[0]['achieved']


def main():
    with (ROOT.parent/'stage56/raw.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['matrix'].startswith('blocks.0.')
                and r['row']=='0' and r['order']=='original']
    assert len(rows)==2
    with tempfile.TemporaryDirectory() as tmp, (ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('matrix sized carry seed cells MHz'.split())
        for row in rows:
            q = np.array(json.loads(row['weights']))
            for narrow in (0,1):
                rtl = sized.rtl if narrow else sized.dot.rtl
                src = rtl(q,'original').replace('module top','module dot')+WRAPPER
                (path/'design.v').write_text(src)
                for carry in (0,1):
                    flag = '' if carry else '-nocarry'
                    script = f'read_verilog design.v; synth_ice40 -top top {flag} -json net.json'
                    subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                    for seed in (1,2,3):
                        out.writerow([row['matrix'],narrow,carry,seed,*place(path,seed)])
                        f.flush()


if __name__=='__main__':
    main()
