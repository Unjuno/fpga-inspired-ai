"""Which two context positions should share a single bit?"""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage556'))
from lut556 import write

SPLITS = ('0123','0213','0312','1203','1302','2301')

if __name__=='__main__':
    write(ROOT,((s,p,g,'hard') for s in range(201,207) for p in SPLITS[1:]
                for g in ('flat','bound')))
