"""Sensitivity of a serialized decode schedule to timing and parallelism."""
from pathlib import Path
from statistics import median
import csv
ROOT = Path(__file__).resolve().parent


def read(n):
    with (ROOT.parent/f'stage{n}/raw.csv').open() as f:
        return list(csv.DictReader(f))


def macs(step,path):
    length = 64+step
    # QKV, output, gated FF inputs and FF output in each of three blocks.
    linear = 3*(96*192+96*96+96*384+192*96)
    if path=='kv' and step:
        return linear+3*2*96*length
    return length*linear+3*2*96*(length*(length+1)//2)


def main():
    rows = read(340)
    selectors = {}
    for n,m in ((334,'base'),(336,'cross'),(336,'onehot'),(335,'rank'),(337,'rank_pop')):
        group = [r for r in read(n) if r['mode']==m]
        selectors[m] = (int(group[0]['cycles']),median(float(r['MHz']) for r in group))
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','path','phase','lanes','clock','selector','positions','macs','scoring','transactions',
                      'backbone_ns','projection_ns','score_ns','selector_ns','total_ns','dense_ns'])
        for mode in ('reference','greedy','full3'):
            for path in ('kv','full'):
                for phase in ('rollout','decode'):
                    block = [r for r in rows if r['mode']==mode and r['path']==path and
                             (phase=='rollout' or int(r['step'])>0)]
                    n = len(block)
                    work = [macs(int(r['step']),path) for r in block]
                    score = sum(int(r['cost']) for r in block)
                    ops = sum(int(r['step']!='0')+1-int(r['skip']) for r in block)
                    for lanes in (16,128,1024):
                        cycles = sum((v+lanes-1)//lanes for v in work)
                        for clock in ('fixed','independent','shared'):
                            for name,(delay,freq) in selectors.items():
                                # Backbone/head ceiling 125 MHz for the coupled case.
                                core = min(125,freq) if clock=='shared' else 100
                                tag = freq if clock=='independent' else core
                                backbone = cycles*1000/core
                                project = n*386*1000/core
                                scoring = score*1000/core
                                selector = ops*delay*1000/tag
                                total = backbone+project+scoring+selector
                                dense = (cycles+n*(386+2944))*1000/(125 if clock=='shared' else 100)
                                out.writerow([mode,path,phase,lanes,clock,name,n,sum(work),score,ops,
                                              backbone,project,scoring,selector,total,dense])


if __name__=='__main__':
    main()
