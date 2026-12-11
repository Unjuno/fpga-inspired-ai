import csv,json,pathlib,statistics as s
R=pathlib.Path(__file__).parent
seeds=(1101,1102,1103)
for key in ('raw','search','checks','timings','time_budget'):
 rows=[r for seed in seeds for r in csv.DictReader((R/f'{key}_{seed}.csv').open())]
 with (R/f'{key}.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
rows=[json.loads(line) for line in (R/'memory.jsonl').read_text().splitlines()]
with (R/'memory.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
