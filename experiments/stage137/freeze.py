"""Extract the first 32 packed output rows following Stage 56."""
import sys
import json
import csv
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage56'))
from dot import trial,compress,digits


def main():
    model = compress(trial.make('A',34101,'eager').eval(),32)
    w = dict(model.named_parameters())['blocks.0.ff.pack.weight'].detach()
    mapping,_ = digits.table(4,True,0)
    q = digits.quant(w,4,mapping)[0][:32,:16].tolist()
    with (ROOT.parent/'stage56/raw.csv').open() as f:
        old = [json.loads(r['weights']) for r in csv.DictReader(f)
               if r['matrix']=='blocks.0.ff.pack.weight' and r['order']=='original']
    assert len(q)==32 and q[:2]==old
    (ROOT/'weights.json').write_text('[\n'+',\n'.join(map(json.dumps,q))+'\n]\n')


if __name__=='__main__':
    main()
