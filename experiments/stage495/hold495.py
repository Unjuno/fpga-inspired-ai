"""Rotate placement seeds and compare registered service timing."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage494'))
from next494 import timed, MODES
from integrated490 import T, Decoder, build, corpus, operands, frozen, joined
from critical469 import measure


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    dec = Decoder(build(path),116)
    _,codes = frozen(116,operands(dec,train,4))
    with (ROOT/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode placement cells regs mhz wires source sink route_ns delay_ns'.split())
        for m in ('baseline',*MODES,'timer'):
            src = joined(codes,1,'rr') if m=='baseline' else timed(codes,1,m)
            (path/'design.v').write_text(src)
            subprocess.run(['yowasp-yosys','-q','-p',
                            'read_verilog design.v; synth_ice40 -top joined -json net.json'],
                           cwd=path,check=True)
            net = json.loads((path/'net.json').read_text())
            for row in pool.map(measure,[(net,p,m) for p in (4,5,6)]):
                out.writerow(row)
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
