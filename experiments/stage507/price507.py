"""Include the bounded ordered result store in routed area and timing."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
for n in (505,506):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from ordered506 import ordered, LIMITS
from price505 import main

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,ordered,(16,),LIMITS)
