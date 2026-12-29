"""Use per-row mapping feedback to choose the input permutation."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage139'))
from partition import order,build,run


def mixed(rows,lanes,mode):
    with (ROOT.parent/'stage140/raw.csv').open() as f:
        results = list(csv.DictReader(f))
    choices = []
    for j,w in enumerate(rows):
        candidates = [r for r in results if int(r['row'])==j]
        assert len(candidates)==3
        winner = min(candidates,key=lambda r:(int(r['luts']),int(r['carries']),int(r['functions'])))
        choices.append(order(w,winner['mode']))
    text = build([[w[i] for i in ix] for w,ix in zip(rows,choices)],lanes,4)
    for j,ix in enumerate(choices):
        source = f'unit{j}(clk,first,plane,'
        pins = '{'+','.join(f'plane[{k}]' for k in reversed(ix))+'}'
        assert text.count(source)==1
        text = text.replace(source,f'unit{j}(clk,first,{pins},')
    return text


if __name__=='__main__':
    run(ROOT,[(8,1,'mapped'),(16,2,'mapped')],mixed)
