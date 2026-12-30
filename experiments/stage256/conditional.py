"""Verify the one-reducer design with data-dependent completion."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage253'))
from verify_scan import main,Quorum


def differs(rows,d):
    for row in rows:
        state = Quorum(row[:64],f'{d}_2')
        for token in row[64:]:
            chosen = next((bits for bits in reversed(state.levels[2:]) if bits.bit_count()>=2),
                          state.levels[1])
            yield chosen!=state.levels[1]
            state.advance(token)


if __name__=='__main__':
    if len(sys.argv)>1:
        main(int(sys.argv[1]),ROOT,True,differs)
    else:
        parts = [(ROOT/f'rows_{d}.csv').read_text() for d in (2,3,6)]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('depth,route,cells,ram,MHz,queries,hits,pairs,replays\n'+''.join(parts))
