"""Count active data and beat-address inputs in the upper two comparator slices."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage306'))
from search306 import thresholds


def pressure(levels):
    data = addr = 0
    for lane in range(8):
        values = [x+128 for x in levels[lane::8]]
        for bit in (4,6):
            chunk = [(v>>bit)&3 for v in values]
            # A change to this field can alter the lane's >= comparison.
            data += sum(any(v%(1<<(i+1)) for v in values) for i in (bit,bit+1))
            addr += sum(any(chunk[j]!=chunk[j^k] for j in range(4)) for k in (1,2))
    return data,addr


def main():
    lo,hi = (thresholds(p).tolist() for p in ('floor2','floor4'))
    with (ROOT.parent/'stage306/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        cuts = [b if int(r['mask'])>>i&1 else a for i,(a,b) in enumerate(zip(lo,hi))]
        data,addr = pressure(cuts)
        r.update(data=data,address=addr,pressure=data+addr)
    best = -1
    for r in sorted(rows,key=lambda a:(a['pressure'],-int(a['total']),int(a['id']))):
        r['front'] = int(int(r['total'])>best)
        best = max(best,int(r['total']))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)


if __name__=='__main__':
    main()
