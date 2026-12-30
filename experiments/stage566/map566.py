"""Map calibrated address-to-weight selectors in isolation and replay every address."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import tempfile
import subprocess
import json
import yowasp_yosys

ROOT = Path(__file__).resolve().parent
CELLS = Path(yowasp_yosys.__file__).parent/'share/ice40/cells_sim.v'


def measure(table):
    entries = [int(v) for v in table.split()]
    assert len(entries)==16
    lines = [f"4'd{i}: w=5'd{v};" for i,v in enumerate(entries)]
    src = ('module selector(input [3:0] a,output reg [4:0] w);\n'
           'always @* case(a)\n'+'\n'.join(lines)+'\nendcase\nendmodule\n')
    checks = [f"a={i}; #1; if(w!==5'd{v}) $fatal(1);" for i,v in enumerate(entries)]
    tb = ('module tb; reg [3:0] a; wire [4:0] w; selector dut(a,w); initial begin\n'
          +'\n'.join(checks)+'\nend endmodule\n')
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/'src.v').write_text(src)
        (path/'tb.v').write_text(tb)
        subprocess.run(['yowasp-yosys','-q','-p',
                        'read_verilog src.v; synth_ice40 -top selector -json net.json; write_verilog -noattr gates.v'],
                       cwd=path,check=True)
        cells = json.loads((path/'net.json').read_text())['modules']['selector']['cells']
        assert all(c['type']=='SB_LUT4' for c in cells.values())
        subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                        '-o','sim',str(CELLS),'gates.v','tb.v'],cwd=path,check=True)
        subprocess.run(['vvp','sim'],cwd=path,check=True)
        return len(cells)


if __name__=='__main__':
    rows = []
    for n in (563,564):
        with (ROOT.parent/f'stage{n}'/'raw.csv').open() as f:
            rows.extend(r for r in csv.DictReader(f) if r['domain']=='329')
    tables = list(dict.fromkeys(r['table'] for r in rows))
    print(len(tables),flush=True)
    with ThreadPoolExecutor(3) as pool:
        prices = dict(zip(tables,pool.map(measure,tables),strict=True))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed policy address distinct lut4 checked'.split())
        for r in rows:
            out.writerow([r['seed'],r['policy'],r['address'],len(set(r['table'].split())),
                          prices[r['table']],16])
