"""Test registered next-flow selection with and without late revision."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import json
import sys
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage490'))
from integrated490 import T, Decoder, build, corpus, operands, frozen, fold, ROOT as JOIN
from critical469 import measure

MODES = ('direct','revise','lock')


def dispatcher(m):
    return (ROOT/'ends.v').read_text().replace('POLICY=0',f'POLICY={MODES.index(m)}')


def joined(codes,m):
    return dispatcher(m)+fold(codes,4)+(JOIN/'join.v').read_text()


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    dec = Decoder(build(path),116)
    _,codes = frozen(116,operands(dec,train,4))
    with (ROOT/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode placement cells regs mhz wires source sink route_ns delay_ns'.split())
        for m in MODES:
            (path/'design.v').write_text(joined(codes,m))
            subprocess.run(['yowasp-yosys','-q','-p',
                            'read_verilog design.v; synth_ice40 -top joined -json net.json'],
                           cwd=path,check=True)
            net = json.loads((path/'net.json').read_text())
            for row in pool.map(measure,[(net,p,m) for p in (1,2,3)]):
                out.writerow(row)
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
