import csv, json, statistics as st, tarfile, pathlib, hashlib
R=pathlib.Path(__file__).resolve().parent
MODES=('packed','selective','reuse_eager','reuse_fused','fused_recompute')
with tarfile.open(R/'measurements.tar.gz','r:gz') as f:
 def read(n):return json.load(f.extractfile(n))
 a=read('micro.json');b=read('training.json');c=read('stress.json')
 assert f.extractfile('exit_status').read().strip()==b'0'
 for line in (R/'SHA256SUMS').read_text().splitlines():
  h,n=line.split();assert hashlib.sha256(f.extractfile(n).read()).hexdigest()==h,n
assert len(a)==50 and len(b)==25 and len(c)==15 and sum(len(x['ns']) for x in a)==600
assert max(e[1] for r in a+c for e in r['error'])<1e-5
rows=[]
def append(scope,rs,ref,mode):
 base={r['seed']:r for r in rs if r['mode']==ref};cur=[r for r in rs if r['mode']==mode];assert set(base)=={r['seed'] for r in cur} and len(cur)==5
 def ms(r):return (st.median(r['ns']) if isinstance(r['ns'],list) else r['ns'])/1e6
 t=[ms(r) for r in cur];v=[100*(1-ms(r)/ms(base[r['seed']])) for r in cur];mem=[r['saved_bytes'] for r in cur];mr=[100*(1-r['saved_bytes']/base[r['seed']]['saved_bytes']) for r in cur]
 rows.append(dict(scope=scope,reference=ref,mode=mode,n=len(cur),median_ms=st.median(t),min_ms=min(t),max_ms=max(t),median_reduction_pct=st.median(v),min_pct=min(v),max_pct=max(v),faster=sum(x>0 for x in v),saved_bytes=st.median(mem),memory_reduction_pct=st.median(mr),max_abs_nll_diff=max(abs(r['nll']-base[r['seed']]['nll']) for r in cur) if 'nll' in cur[0] else ''))
for n,d,m in sorted({(r['n'],r['d'],r['m']) for r in a}):
 rs=[r for r in a if (r['n'],r['d'],r['m'])==(n,d,m)];scope=f'ffn_{n}_{d}_{m}'
 for mode in MODES:append(scope,rs,'packed',mode)
 append(scope,rs,'reuse_eager','reuse_fused')
for mode in MODES:append('decoder_80_steps',b,'packed',mode)
with (R/'summary.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]),lineterminator='\n');w.writeheader();w.writerows(rows)
print((R/'summary.csv').read_text())
