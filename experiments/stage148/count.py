"""Attribute cell differences to mapped primitive counts before packing."""
import csv
import json
import sys
import subprocess
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for stage in (143,146):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from registers import central,permuted
from shared import circuit


def main():
    rows = json.loads((ROOT.parent/'stage137/weights.json').read_text())[:8]
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage mode luts carries dffs'.split())
        for stage,builder in ((139,permuted),(143,circuit),(146,central)):
            for mode in ('compact','lut'):
                (path/'design.v').write_text(builder(rows,1,mode))
                script = 'read_verilog design.v; synth_ice40 -nobram -top top -json net.json'
                subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())['modules']['top']
                types = [c['type'] for c in net['cells'].values()]
                out.writerow([stage,mode,types.count('SB_LUT4'),types.count('SB_CARRY'),
                              sum(k.startswith('SB_DFF') for k in types)])
                f.flush()


if __name__=='__main__':
    main()
