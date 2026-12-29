"""Rebuild and simulate the registered circuits independently of the P&R runs."""
from route import ROOT, WRAPPER, sized
from simulate import simulate
import csv
import json
import numpy as np
from pathlib import Path
import tempfile
import subprocess


def main():
    with (ROOT.parent/'stage56/raw.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['matrix'].startswith('blocks.0.')
                and r['row']=='0' and r['order']=='original']
    assert len(rows)==2
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for row in rows:
            q = np.array(json.loads(row['weights']))
            for rtl in (sized.rtl, sized.dot.rtl):
                src = rtl(q,'original').replace('module top','module dot')+WRAPPER
                (path/'design.v').write_text(src)
                for flag in ('','-nocarry'):
                    script = f'read_verilog design.v; synth_ice40 -top top {flag} -json net.json'
                    subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                    net = json.loads((path/'net.json').read_text())['modules']['top']
                    simulate(net,q,2)
                    print(row['matrix'],rtl.__module__,flag,'passed',flush=True)


if __name__=='__main__':
    main()
