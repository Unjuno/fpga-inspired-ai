import csv
from pathlib import Path
from statistics import median

for stage in (371,372):
    with (Path(__file__).resolve().parent.parent/f'stage{stage}'/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    assert len(rows)==384
    print(stage,'flips',sum(int(r['flips']) for r in rows))
    for profile,width in sorted({(r['profile'],r['width']) for r in rows}):
        subset=[r for r in rows if (r['profile'],r['width'])==(profile,width)]
        print(profile,width,end=' ')
        for p in ('fixed','refill','sorted','longest'):
            group=[r for r in subset if r['policy']==p]
            if p=='fixed':
                base={(r['block'],r['rep']):int(r['ns']) for r in group}
            speed=median(base[r['block'],r['rep']]/int(r['ns']) for r in group)
            util=sum(int(r['steps']) for r in group)/sum(int(width)*int(r['ticks']) for r in group)
            print(f'{util:.1%}/{speed:.3f}',end=' ')
        print()
