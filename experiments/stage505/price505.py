"""Route the same arithmetic engine with four job selection policies."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import json
import tempfile
import subprocess

ROOT = Path(__file__).resolve().parent
for n in (499,504):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from verify504 import T, Decoder, build, corpus, operands, frozen, design, DEPTHS, POLICIES
from route499 import measure


@T.inference_mode()
def main(path,root=ROOT,builder=design,depths=DEPTHS,policies=POLICIES):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    dec = Decoder(build(path),116)
    _,codes = frozen(116,operands(dec,train,4))
    with (root/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth policy placement cells regs mhz wires ram'.split())
        for d in depths:
            for policy in policies:
                (path/'design.v').write_text(builder(codes,d,policy))
                subprocess.run(['yowasp-yosys','-q','-p',
                                'read_verilog design.v; synth_ice40 -top windowed -json net.json'],
                               cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())
                for row in pool.map(measure,[(net,p,policy) for p in (4,5,6)]):
                    out.writerow([d,*row])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
