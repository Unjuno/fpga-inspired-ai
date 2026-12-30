"""Measure standalone arbitration costs for the two-flow dispatcher."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import sys
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parent
for n in (464,488):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from replay488 import design
from replicate464 import run


def measure(job):
    return run(job)[0]


def main(path):
    with (ROOT/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('reserve mode placement cells regs mhz wires'.split())
        for r,m in [(4,'rr'),(0,'rr'),(1,'rr'),(1,'long'),(1,'cap3'),(1,'old')]:
            (path/'design.v').write_text(design(r,m))
            subprocess.run(['yowasp-yosys','-q','-p',
                            'read_verilog design.v; synth_ice40 -top dispatch -json net.json'],
                           cwd=path,check=True)
            net = json.loads((path/'net.json').read_text())
            for row in pool.map(measure,[(net,p,m) for p in (1,2,3)]):
                out.writerow([r,*row])
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
