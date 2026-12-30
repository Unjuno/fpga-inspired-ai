"""Route the expanded calibration frontier."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage328'))
from wires328 import run


def frontier():
    with (ROOT.parent/'stage331/raw.csv').open() as f:
        return {r['pressure']:r for r in csv.DictReader(f) if r['front']=='1'}


if __name__=='__main__':
    run(ROOT,frontier())
