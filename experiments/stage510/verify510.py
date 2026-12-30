"""Reuse the tagged arithmetic bench with independent flow rings."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
for n in (504,509):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from local509 import run, POLICIES
from verify504 import main, dispatcher, fold


def design(codes,d,policy):
    src = (ROOT/'local.v').read_text().replace('D=16',f'D={d}').replace('POLICY=0',f'POLICY={POLICIES.index(policy)}')
    return dispatcher('revise')+fold(codes,4)+src


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,design,POLICIES,run)
