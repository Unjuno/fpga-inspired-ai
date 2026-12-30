from pathlib import Path
import csv


def read(stage):
    with (Path(__file__).resolve().parent.parent/f'stage{stage}/raw.csv').open() as f:
        return list(csv.DictReader(f))


for target in '123':
    values = {}
    for stage,key in [(462,'policy'),(463,'fit')]:
        for r in read(stage):
            if r.get('target',r.get('placement'))==target:
                name = r[key]
                values[name] = values.get(name,0)+int(r['wires'])
    print(target,values)
