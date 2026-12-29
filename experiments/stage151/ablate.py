"""Toggle width reduction and arithmetic extraction independently."""
import csv
import sys
import json
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage150'))
from trace import trace,STEPS,permuted,inline


def main():
    rows = json.loads((ROOT.parent/'stage137/weights.json').read_text())
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('start source width extract luts carries dffs'.split())
        for start in (0,8,16,24):
            for label,builder in [('modules',permuted),('inline',inline)]:
                source = builder(rows[start:start+8],1,'lut')
                for width,extract in ((1,1),(0,1),(1,0),(0,0),(2,1)):
                    steps = [(k,('wreduce; '*width+'check') if k=='width'
                              else cmd.replace('alumacc;','') if not extract else cmd)
                             for k,cmd in STEPS]
                    final = list(trace(Path(tmp),source,steps))[-1]
                    out.writerow([start,label,width,extract,*final[-3:]])
                    f.flush()


if __name__=='__main__':
    main()
