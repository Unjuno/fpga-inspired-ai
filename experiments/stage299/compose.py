"""Can LUT factoring exploit trailing zeros in quantized thresholds?"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (294,297):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from narrow import collect,thresholds,verify
from factor import build

MODES = [f'{p}_{m}' for p in ('near2','floor4') for m in ('mux2','serial','pairs','constant')]

if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        p,m = mode.split('_')
        limits = thresholds(p).tolist()
        verify(ROOT,mode,limits,build(m,limits))
    else:
        collect(ROOT,MODES)
