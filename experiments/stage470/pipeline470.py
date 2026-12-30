"""Split signed 8x6 products into registered high and low partial products."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage469'))
from critical469 import T, Decoder, corpus, build, operands, frozen, measure, HEADER
from dot455 import circuit
from vectors445 import design


def split(k):
    assert k in (2,3,4)
    return (ROOT/'split.v').read_text().replace('K=3',f'K={k}')


def source(codes,k):
    return circuit(codes,'both').replace(design('both'),split(k))


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,rows = corpus(ROOT.parent/'stage352')
    api = build(path)
    with (ROOT/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER)
        for head in (116,117,118):
            _,codes = frozen(head,operands(Decoder(api,head),rows,4))
            for k in (2,3,4):
                (path/'design.v').write_text(source(codes,k))
                subprocess.run(['yowasp-yosys','-q','-p',
                                'read_verilog design.v; synth_ice40 -top head -json net.json'],
                               cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())
                for row in pool.map(measure,[(net,p,f'split{k}') for p in (1,2,3)]):
                    out.writerow([head,*row])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
