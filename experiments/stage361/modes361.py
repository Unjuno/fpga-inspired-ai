"""Replay three feedback patterns on groups disjoint from the first sweep."""
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage359'))
from pipe359 import bench,build,PATHS,MODES

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        bench(build(tmp),ROOT,PATHS,(4,),MODES,(16,),8,offset=320)
