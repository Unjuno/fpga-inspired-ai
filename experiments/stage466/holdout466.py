"""Test the fixed spatial split on three additional placement seeds."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import sys
import json
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage464'))
from replicate464 import T, Decoder, build, corpus, operands, frozen, synth, run, replicate
from report464 import report


@T.inference_mode()
def main(path,output=ROOT,seeds=(4,5,6)):
    assert T.get_num_threads()==1
    _,rows = corpus(ROOT.parent/'stage352')
    api = build(path)
    with (output/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head mode placement cells regs mhz wires'.split())
        for head in (116,117,118):
            cal = operands(Decoder(api,head),rows,4)
            synth(path,frozen(head,cal)[1])
            design = json.loads((path/'net.json').read_text())
            _,placed = run((design,1,'base'))
            split = replicate(design,placed,'spatial')
            jobs = [(net,p,mode) for p in seeds
                    for net,mode in [(design,'base'),(split,'spatial')]]
            for row,_ in pool.map(run,jobs):
                out.writerow([head,*row])
                f.flush()
    report(output/'raw.csv')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
