import json, pathlib, statistics as st, csv
R=pathlib.Path(__file__).resolve().parent
micro=json.loads((R/'micro.json').read_text());train=json.loads((R/'training.json').read_text())
assert len(micro)==40 and len(train)==20 and sum(len(x['ns']) for x in micro)==480
assert len({(r['seed'],r['n'],r['d'],r['m'],r['mode']) for r in micro})==40
assert len({(r['seed'],r['mode']) for r in train})==20
assert all(len(r['ns'])==12 and min(r['ns'])>0 for r in micro)
assert all(len(r['curve'])==8 and r['ns']>0 for r in train)
assert max(e[1] for r in micro for e in r['error'])<1e-5
med=st.median
rows=[]
for n,d,m in sorted({(r['n'],r['d'],r['m']) for r in micro}):
 rs=[r for r in micro if (r['n'],r['d'],r['m'])==(n,d,m)]
 b={r['seed']:r for r in rs if r['mode']=='packed'}
 for mode in ('packed','checkpoint','selective','full'):
  a=[r for r in rs if r['mode']==mode];t=[100*(1-med(r['ns'])/med(b[r['seed']]['ns'])) for r in a]
  mem=[100*(1-r['saved_bytes']/b[r['seed']]['saved_bytes']) for r in a]
  rows.append(dict(scope=f'ffn_{n}_{d}_{m}',mode=mode,n=len(a),median_time_ms=med(med(r['ns'])/1e6 for r in a),min_time_ms=min(med(r['ns'])/1e6 for r in a),max_time_ms=max(med(r['ns'])/1e6 for r in a),median_reduction_pct=med(t),min_reduction_pct=min(t),max_reduction_pct=max(t),faster=sum(v>0 for v in t),saved_bytes=med(r['saved_bytes'] for r in a),memory_reduction_pct=med(mem),max_abs_nll_diff=''))
b={r['seed']:r for r in train if r['mode']=='packed'}
for mode in ('packed','checkpoint','selective','full'):
 a=[r for r in train if r['mode']==mode];t=[100*(1-r['ns']/b[r['seed']]['ns']) for r in a];mem=[100*(1-r['saved_bytes']/b[r['seed']]['saved_bytes']) for r in a]
 rows.append(dict(scope='decoder_80_steps',mode=mode,n=len(a),median_time_ms=med(r['ns']/1e6 for r in a),min_time_ms=min(r['ns']/1e6 for r in a),max_time_ms=max(r['ns']/1e6 for r in a),median_reduction_pct=med(t),min_reduction_pct=min(t),max_reduction_pct=max(t),faster=sum(v>0 for v in t),saved_bytes=med(r['saved_bytes'] for r in a),memory_reduction_pct=med(mem),max_abs_nll_diff=max(abs(r['nll']-b[r['seed']]['nll']) for r in a)))
with (R/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print((R/'summary.csv').read_text())
