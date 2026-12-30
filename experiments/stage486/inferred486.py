"""Check automatically selected memory implementations with blocked producers."""
from pathlib import Path
import csv
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage484'))
from gates484 import T, Decoder, build, corpus, operands, frozen, prepare, gates
from queue481 import design


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    order,codes = frozen(116,operands(dec,train,4))
    n = prepare(path,operands(dec,test,1,2),order,codes)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode depth beats burst peak stalls cycles ram'.split())
        for s,d in ((2,4),(4,6)):
            for kind in ('ring','shift'):
                stats = gates(path,design(codes,s,d,kind),n,s,d,16)
                ram = (path/'gates.v').read_text().count('SB_RAM40_4K ')
                out.writerow([f'{kind}{4//s}',d,n,16,*stats,ram])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
