import json
from pathlib import Path
from statistics import median, mean

rows = [json.loads(line) for line in Path(__file__).with_name('raw.jsonl').read_text().splitlines()]
assert len({(r['route'],r['seed'],r['micro']) for r in rows}) == len(rows) == 132
for r in rows:
    r['ms'] = mean(r['ns'][1:])/1e6
    r['key'] = (r['route'],r['micro'])
print('max grad and weight deviations', max(r['grad_rel'] for r in rows),
      max(r['weight_max'] for r in rows))
print('max within-seed NLL spread', max(max(a)-min(a) for a in
      [[r['nll'] for r in rows if r['seed']==s] for s in range(34101,34105)]))
for cap in (12,16,20,24,28,32,36,40,48):
    for uniform in (True,False):
        options = [r for r in rows if r['seed']==34101 and r['saved']<=cap*2**20
                   and (not uniform or len(set(r['route']))==1)]
        if not options:
            continue
        pick = min(options,key=lambda r:r['ms'])
        held = [r for r in rows if r['seed']!=34101 and r['key']==pick['key']]
        assert len(held)==3 and max(r['saved'] for r in held)<=cap*2**20
        print(cap, uniform, pick['key'], round(pick['saved']/2**20,2),
              round(median(r['ms'] for r in held),3))
