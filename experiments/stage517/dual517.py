"""Independent source registers and a shared, stall-stable request port."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
for n in (512,516):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from terms512 import mac, main
from model516 import POLICIES, run


def design(codes,d,policy):
    src = (ROOT/'dual.v').read_text().replace('D=16',f'D={d}')
    return mac(codes)+src.replace('POLICY=0',f'POLICY={POLICIES.index(policy)}')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,design,POLICIES,run)
