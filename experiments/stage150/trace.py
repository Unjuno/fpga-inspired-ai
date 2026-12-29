"""Trace intermediate arithmetic widths through Yosys synth_ice40."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage149'))
from boundary import inline,permuted

STEPS = [
    ('flat','synth_ice40 -nobram -top top -run begin:coarse'),
    ('clean','opt_expr; check; opt_clean'),
    ('opt','opt -nodffe -nosdff; fsm; opt'),
    ('width','wreduce'),
    ('share','peepopt; opt_clean; share'),
    ('memory','techmap -map +/cmp2lut.v -D LUT_WIDTH=4; opt_expr; opt_clean; memory_dff'),
    ('alu','alumacc; opt; memory -nomap; opt_clean'),
    ('ram','synth_ice40 -nobram -top top -run map_ram:map_gates'),
    ('gates','synth_ice40 -nobram -top top -run map_gates:map_ffs'),
    ('ffs','synth_ice40 -nobram -top top -run map_ffs:map_luts'),
    ('final','synth_ice40 -nobram -top top -run map_luts:'),
]


def trace(path,source,steps=STEPS):
    (path/'design.v').write_text(source)
    script = ['read_verilog design.v']
    for name,cmd in steps:
        script.extend([cmd,f'select top; write_json -selected {name}.json; select -clear'])
    (path/'run.ys').write_text('\n'.join(script)+'\n')
    subprocess.run(['yowasp-yosys','-q','-s','run.ys'],cwd=path,check=True)
    for name,_ in steps:
        cells = list(json.loads((path/f'{name}.json').read_text())['modules']['top']['cells'].values())
        def bits(types,pin):
            return sum(len(c['connections'][pin]) for c in cells if c['type'] in types)
        types = [c['type'] for c in cells]
        yield [name,bits(['$add','$sub','$neg'],'Y'),bits(['$alu'],'Y'),bits(['$macc','$macc_v2'],'Y'),
               bits(['$dff','$sdff','$dffe','$sdffe'],'Q'),
               types.count('SB_LUT4'),types.count('SB_CARRY'),sum(t.startswith('SB_DFF') for t in types)]


def main():
    rows = json.loads((ROOT.parent/'stage137/weights.json').read_text())[:8]
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode source step arithmetic alu macc registers luts carries dffs'.split())
        for mode in ('compact','lut'):
            for label,builder in [('modules',permuted),('inline',inline)]:
                for row in trace(Path(tmp),builder(rows,1,mode)):
                    out.writerow([mode,label,*row])
                f.flush()


if __name__=='__main__':
    main()
