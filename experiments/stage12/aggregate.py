import csv,glob,json,pathlib
R=pathlib.Path(__file__).parent
for stem,pattern in [('model_attention','model_attention_11*.csv'),('model_timing','model_timing_11*.csv'),('cache','cache_11*.csv'),('training','training_11*.csv'),('training_checks','training_checks_11*.csv'),('adapt','adapt_11*.csv'),('attention_stress','attention_stress_12*.csv'),('attention_checks','attention_checks_12*.csv')]:
 rows=[r for f in sorted(R.glob(pattern)) for r in csv.DictReader(open(f))]
 with open(R/(stem+'.csv'),'w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
mem=[json.loads(l) for p in sorted(R.glob('mem_*.jsonl')) for l in p.read_text().splitlines() if l.strip()]
with open(R/'memory.csv','w') as f:w=csv.DictWriter(f,fieldnames=list(mem[0]));w.writeheader();w.writerows(mem)
