"""Separate event detector width from the four-lane projection granularity."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage262'))
from events import T,run

MODES = ['dense']+[f'{w}_{t}' for w in (1,2,4,8,16,96) for t in (4,8,16)]


def measure(a,mode):
    if mode=='dense':
        return a,(a.numel(),a.numel()//4,a.numel()//96)
    width,threshold = map(int,mode.split('_'))
    rows = a.reshape(len(a),95,-1,width).unbind(1)
    state = rows[0]
    held = [state]
    lanes,blocks,scans = state.numel(),state.numel()//4,len(a)
    for row in rows[1:]:
        emit = (row-state).abs().amax(-1,keepdim=True)>threshold
        state = T.where(emit,row,state)
        held.append(state)
        lanes += int(emit.sum())*width
        changed = emit.expand_as(row).reshape(len(a),24,4).any(-1)
        blocks += int(changed.sum())
        scans += int(changed.any(1).sum())
    return T.stack(held,1).reshape_as(a),(lanes,blocks,scans)


def report(root,modes):
    parts = [(root/f'rows_{s}.csv').read_text() for s in (116,117,118)]
    assert all(len(p.splitlines())==2*len(modes) for p in parts)
    (root/'raw.csv').write_text('seed,dataset,mode,tokens,lanes,writes,scans,correct,flips,max_error\n'+''.join(parts))


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]),ROOT,MODES,measure)
    else:
        report(ROOT,MODES)
