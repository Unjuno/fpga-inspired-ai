from collections import defaultdict
import csv
from pathlib import Path
from statistics import median


def read(stage,n,fields):
    with (Path(__file__).resolve().parents[1]/f'stage{stage}'/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows)==len({tuple(r[k] for k in fields.split()) for r in rows})==n
    return rows


def main():
    rows = read(58,96,'matrix row order sized carry')
    sums = defaultdict(lambda:[0,0])
    for r in rows:
        key = (r['order'],r['sized'],r['carry'])
        sums[key][0] += int(r['luts'])
        sums[key][1] += int(r['carries'])
        assert r['carry']=='1' or int(r['carries'])==0
    for key in sorted(sums):
        print(*key,*sums[key])
    for stage,n,fields in [(59,24,'matrix sized carry'),(60,48,'matrix cuts latency')]:
        groups = defaultdict(list)
        for r in read(stage,n,fields+' seed'):
            groups[tuple(r[k] for k in fields.split())].append(r)
        for key,group in groups.items():
            assert {r['seed'] for r in group}=={'1','2','3'}
            cells = {int(r['cells']) for r in group}
            assert len(cells)==1
            mhz = median(float(r['MHz']) for r in group)
            print(stage,*key,cells.pop(),round(mhz,2),round(1000*int(group[0].get('latency',1))/mhz,2))


if __name__=='__main__':
    main()
