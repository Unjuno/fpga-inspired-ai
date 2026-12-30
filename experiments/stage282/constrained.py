"""Test temporal certificates when the eligible vocabulary changes during decoding."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (281,226):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from greedy import run
from veto import blocked

MODES = ('greedy','short3','full3','full4')


def mask(mode,history,keys):
    if mode=='greedy':
        return
    k = int(mode[-1])
    span = 8 if mode=='short3' else 32
    for row,seq in enumerate(history.tolist()):
        forbidden = blocked(seq,k,span)
        if forbidden:
            keys[row,list(forbidden)] = -(1<<50)


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]),ROOT,MODES,mask)
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==643*len(MODES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,correct,r3,r11,r19,r32,failed,cost,vetoed,distinct,repeat4\n'+''.join(parts))
