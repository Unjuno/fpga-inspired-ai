from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
for n in (505,510):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from verify510 import design, POLICIES
from price505 import main


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,design,(8,16),POLICIES)
