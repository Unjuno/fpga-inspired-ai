"""Synthesize explicit high-bit comparisons against Stage 293 boundaries."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (292,293):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from slices import thresholds,POLICIES
from thresholds import design,verify


def width(policy):
    return 1 if policy=='zero' else 8 if policy=='exact' else int(policy[-1])


def narrow(limits,bits):
    assert all(x%(1<<(8-bits))==0 for x in limits)
    return design(limits).replace('[i*8+:8]',f'[i*8+{8-bits}+:{bits}]')


def collect(root,modes):
    parts = [(root/f'rows_{m}.csv').read_text() for m in modes]
    assert all(len(p.splitlines())==3 for p in parts)
    (root/'raw.csv').write_text('mode,route,cells,ram,MHz,beats,queries,cycles\n'+''.join(parts))


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in POLICIES
        levels = thresholds(mode).tolist()
        verify(ROOT,mode,levels,narrow(levels,width(mode)))
    else:
        collect(ROOT,POLICIES)
