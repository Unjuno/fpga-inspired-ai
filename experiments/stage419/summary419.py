"""Combine streaming cycle counts with the three-seed frequency estimates."""
from pathlib import Path
from statistics import median
import csv
ROOT=Path(__file__).resolve().parent


def read(stage):
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open() as f:
        return list(csv.DictReader(f))


if __name__=='__main__':
    traces=read(416)
    assert len(traces)==1024
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('policy slots order cells cycles mhz min_mhz us common50_us'.split())
        for stage in (417,418):
            rows=read(stage)
            assert len(rows)==(18 if stage==417 else 6)
            for policy in (('banks','shift') if stage==417 else ('combined',)):
                for d in ((1,2,4) if stage==417 else (2,4)):
                    routes=[r for r in rows if r.get('policy','combined')==policy and
                            (int(r['slots'])==6*d if stage==417 else int(r['depth'])==d)]
                    freq=[float(r['mhz']) for r in routes]
                    assert len(freq)==3
                    for order in ('phase','mixed'):
                        g=[int(r['cycles']) for r in traces if int(r['depth'])==d and r['order']==order
                           and (r['storage'],r['priority'])==(('shared','oldest') if policy=='shift' else ('banks','rr'))]
                        assert len(g)==32
                        t=median(g)
                        w.writerow([policy,6*d,order,routes[0]['cells'],t,median(freq),min(freq),
                                    t/median(freq),t/50 if min(freq)>=50 else ''])
