"""Evaluate timing on fresh placement seeds, including the strict control."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage525'))
from path525 import design, base, main, POLICIES


def builder(codes,d,m):
    return base(codes,d,m) if m=='strict' else design(codes,d,m)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,builder,(16,),('strict',*POLICIES),range(7,13))
