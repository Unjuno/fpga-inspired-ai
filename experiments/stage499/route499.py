"""Price the tagged window at matched placement seeds."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import sys
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage498'))
from rtl498 import T, Decoder, build, corpus, operands, frozen, design, DEPTHS
from critical469 import run


def measure(job):
    row,_,report = run(job,details=True)
    return (*row,report["utilization"]["ICESTORM_RAM"]["used"])


@T.inference_mode()
def main(path,root=ROOT,builder=design,depths=DEPTHS):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    dec = Decoder(build(path),116)
    _,codes = frozen(116,operands(dec,train,4))
    with (root/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth placement cells regs mhz wires ram'.split())
        for d in depths:
            (path/'design.v').write_text(builder(codes,d))
            subprocess.run(['yowasp-yosys','-q','-p',
                            'read_verilog design.v; synth_ice40 -top windowed -json net.json'],
                           cwd=path,check=True)
            net = json.loads((path/'net.json').read_text())
            for row in pool.map(measure,[(net,p,d) for p in (4,5,6)]):
                out.writerow(row)
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
