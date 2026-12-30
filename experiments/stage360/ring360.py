"""Vary number of independently owned KV buffers with two fixed stage workers."""
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage359'))
from pipe359 import bench,build

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        bench(build(tmp),ROOT,('ring1','ring2','ring3','ring4'),(4,),('greedy',),(2,8,32),8)
