"""Inspect timing paths with and without same-cycle ring reuse."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import json
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage522'))
from credit522 import T, Decoder, build, corpus, operands, frozen, design as base
from critical469 import measure

POLICIES = ('base','parallel','defer','both')


def design(codes,d,policy):
    src = base(codes,d,'3')
    if policy in ('parallel','both'):
        # A locked writer stays eligible until acceptance.
        assert 'writing[flow] && !reset && space[flow]' in src
        src = src.replace('writing[flow] && !reset && space[flow]', '!reset && (|candidates)')
    if policy in ('defer','both'):
        assert ' || (pop && selected==g)' in src
        src = src.replace(' || (pop && selected==g)','')
    return src


@T.inference_mode()
def main(path,root=ROOT,builder=design,depths=(16,),policies=POLICIES,placements=(4,5,6)):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    dec = Decoder(build(path),116)
    _,codes = frozen(116,operands(dec,train,4))
    with (root/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth policy placement cells regs mhz wires source sink route_ns delay_ns'.split())
        for d in depths:
            for policy in policies:
                (path/'design.v').write_text(builder(codes,d,policy))
                subprocess.run(['yowasp-yosys','-q','-p',
                                'read_verilog design.v; synth_ice40 -top windowed -json net.json'],
                               cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())
                for row in pool.map(measure,[(net,p,policy) for p in placements]):
                    out.writerow([d,*row])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
