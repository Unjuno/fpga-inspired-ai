"""Route the self-inverse maps through the Stage 451 harness."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage451'))
from link451 import main

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,'stage452',('star2','star3','star4'))
