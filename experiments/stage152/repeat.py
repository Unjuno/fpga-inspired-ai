"""Simulate mapped circuits and route one vs two width-reduction passes."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage150'))
from trace import STEPS,permuted
from fanout import verify,place


def main():
    lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
    rows = json.loads((ROOT.parent/'stage137/weights.json').read_text())
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('start width seed cells MHz'.split())
        for start in (0,24):
            selected = rows[start:start+8]
            (path/'design.v').write_text(permuted(selected,1,'lut'))
            verify(path,selected,1)
            for width in (1,2):
                script = ['read_verilog design.v']
                for k,cmd in STEPS:
                    script.append(('wreduce; '*width+'check') if k=='width' else cmd)
                script += ['write_json net.json','write_verilog -noattr -noexpr mapped.v']
                (path/'run.ys').write_text('\n'.join(script)+'\n')
                subprocess.run(['yowasp-yosys','-q','-s','run.ys'],cwd=path,check=True)
                subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                                '-o','mapped','mapped.v',str(lib),'tb.v'],cwd=path,check=True)
                subprocess.run(['vvp','mapped'],cwd=path,check=True)
                for seed in (1,2,3):
                    out.writerow([start,width,seed,*place(path,seed)])
                    f.flush()


if __name__=='__main__':
    main()
