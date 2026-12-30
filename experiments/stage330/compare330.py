"""Compare predicted pressure with routed resources and held-out reuse."""
from pathlib import Path
import csv
from statistics import median
from scipy.stats import spearmanr
ROOT = Path(__file__).resolve().parent


def read(n):
    with (ROOT.parent/f'stage{n}/raw.csv').open() as f:
        return list(csv.DictReader(f))


def main():
    bank = {r['id']:r for r in read(327)}
    routes,tests = read(328),read(329)
    rows = []
    for k in dict.fromkeys(r['mode'] for r in routes):
        model = bank[k]
        group = [r for r in routes if r['mode']==k]
        assert len(group)==3
        samples = [r for r in tests if r['policy']==k]
        assert len(samples)==1107
        rows.append(dict(id=k,pressure=int(model['pressure']),calibration=int(model['total']),
                         cells=int(group[0]['cells']),wires=median(int(r['wires']) for r in group),
                         MHz=median(float(r['MHz']) for r in group),
                         skips=sum(int(r['skips']) for r in samples),cost=sum(int(r['cost']) for r in samples)))
    for a in rows:
        a['front'] = int(not any(b['cells']<=a['cells'] and b['wires']<=a['wires'] and b['skips']>=a['skips']
                                 and (b['cells'],b['wires'],b['skips'])!=(a['cells'],a['wires'],a['skips'])
                                 for b in rows))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n')
        out.writeheader()
        out.writerows(rows)
    for field in ('cells','wires','MHz','skips'):
        print(field,spearmanr([r['pressure'] for r in rows],[r[field] for r in rows]).statistic)


if __name__=='__main__':
    main()
