"""Keep only the high bits of the signed threshold after full-precision setup."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage203'))
from reuse import shared,run
from collect_bank import report

MODES = ['high16','high12']


def narrow(path,qa,mode):
    assert mode in MODES
    shift = 44-int(mode[4:])
    src = shared(path,qa,'compare')
    assert 'stop_now = acc < bound;' in src
    return src.replace('stop_now = acc < bound;',
        f'stop_now = $signed(acc[43:{shift}]) < $signed(bound[43:{shift}]);')


if __name__=='__main__':
    if len(sys.argv)>1:
        run(ROOT,sys.argv[1],sys.argv[2],narrow)
    else:
        report(ROOT,MODES)
