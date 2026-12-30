"""Report paired differences using the same head and placement."""
import csv
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent


def read(stage):
    with (ROOT/f'stage{stage}/raw.csv').open() as f:
        return list(csv.DictReader(f))


def report(rows,baseline):
    base = {(r['head'],r['placement']):r for r in rows if r['mode']==baseline}
    for mode in dict.fromkeys(r['mode'] for r in rows):
        group = [r for r in rows if r['mode']==mode]
        print(mode,len(group),end=' ')
        for metric in ['cells','regs','mhz','wires']:
            values = [float(r[metric]) for r in group]
            diff = [v-float(base[r['head'],r['placement']][metric]) for v,r in zip(values,group)]
            print(metric,round(median(values),3),round(median(diff),3),sum(x>0 for x in diff),end=' | ')
        print('bus launches',sum(r['source'].startswith('bus') for r in group))


if __name__=='__main__':
    report(read(469)+read(470),'base')
    report(read(472),'split3')
    for mode,latency in [('split3',5),('decoded',6)]:
        base = {(r['head'],r['placement']):r for r in read(466) if r['mode']=='base'}
        ratios,first,areas = [],[],[]
        for r in read(472):
            if r['mode']==mode:
                ref = base[r['head'],r['placement']]
                ratio = float(r['mhz'])/float(ref['mhz'])
                ratios.append(ratio)
                first.append((3+latency)/(7*ratio))
                areas.append(int(r['cells'])-int(ref['cells']))
        print(mode,'vs Stage 466',median(ratios),median(first),median(areas),sum(x<1 for x in first))
