"""Route the two controls after removing same-cycle reuse."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage529'))
from control529 import design, POLICIES
from path525 import main


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,design,(16,),POLICIES,range(7,13))
