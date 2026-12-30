from pathlib import Path
import csv
from statistics import median
ROOT=Path(__file__).resolve().parent.parent
for stage in (384,385,386):
    with (ROOT/f'stage{stage}'/'raw.csv').open() as f:
        rows=list(csv.DictReader(f))
    print(stage,len(rows),'ID mismatches',sum(int(r['flips']) for r in rows))
    if stage==384:
        continue
    for profile in sorted(set((r['cap'],r.get('stop')) for r in rows)):
        group=[r for r in rows if (r['cap'],r.get('stop'))==profile]
        def key(r):
            return r['seed'],r['block'],r['rep']
        print(profile)
        for policy in sorted(set(r['policy'] for r in group)):
            subset=[r for r in group if r['policy']==policy]
            def ratio(ref,metric):
                base={key(r):int(r[metric]) for r in group if r['policy']==ref}
                return round(median(int(r[metric])/base[key(r)] for r in subset),4)
            if stage==385:
                print(policy,ratio('dense','total_ns'),ratio('pack','total_ns'),
                      min(int(r['ticks']) for r in subset),max(int(r['ticks']) for r in subset))
            else:
                print(policy,ratio('packed','pre_ns'),ratio('packed','total_ns'),
                      max(int(r['prefix_words']) for r in subset),max(float(r['trace_max']) for r in subset))
