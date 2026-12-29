"""Route both local minima using the same shared table emitter."""
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage143'))
from shared import circuit,run


def builder(rows,lanes,mode):
    plans = json.loads((ROOT.parent/'stage144/plans.json').read_text())
    records = plans[f'{len(rows)}_{mode}']
    groups = [[tuple(map(tuple,g)) for g in row] for row in records]
    assert len(groups)==len(rows)
    for w,row in zip(rows,groups):
        assert sorted(t for g in row for t in g)==[(i,v) for i,v in enumerate(w) if v]
    return circuit(rows,lanes,mode,groups)


if __name__=='__main__':
    run(ROOT,[(n,1,m) for n in (4,8) for m in ('lut','share')],builder)
