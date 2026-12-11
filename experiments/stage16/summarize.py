#!/usr/bin/env python3
"""Aggregate paired metrics without combining unmatched model/seed results."""
import csv, glob, pathlib
import pandas as pd
R=pathlib.Path(__file__).resolve().parent
for key in ['raw','timings','checks','search','extra_timings','extra_checks']:
 files=sorted(R.glob(key+'_[0-9]*.csv'))
 assert len(files)==3, (key,files)
 pd.concat([pd.read_csv(f) for f in files],ignore_index=True).to_csv(R/(key+'.csv'),index=False)
r=pd.read_csv(R/'raw.csv'); e=pd.read_csv(R/'extra_timings.csv'); c=pd.read_csv(R/'checks.csv'); a=pd.read_csv(R/'extra_checks.csv')
rows=[]
for phase in ['zero','ft','scratch320']:
 p=r[r.phase==phase].copy(); ref=r[r.phase==('ft' if phase=='scratch320' else phase)].query('mode=="dense"').set_index('seed').test_nll
 p['delta_nll']=p.test_nll-p.seed.map(ref)
 for name,z in p.groupby('mode'):
  rows.append(dict(phase=phase,mode=name,n=len(z),params=int(z.params.iloc[0]),block_linear_mac=int(z.block_linear_mac.iloc[0]),cache_elements=int(z.cache_elements.iloc[0]),median_ppl=z.test_ppl.median(),median_delta_nll=z.delta_nll.median(),min_delta_nll=z.delta_nll.min(),max_delta_nll=z.delta_nll.max(),median_train_sec=z.train_sec.median(),nll_noninferior=int((z.delta_nll<=.05).sum())))
pd.DataFrame(rows).to_csv(R/'summary.csv',index=False)
rows=[]
for (kind,B,T),p in e.groupby(['kind','B','T']):
 p=p.pivot(index='seed',columns='mode',values='ms')
 for name in p.columns:
  base='packed_native' if name.startswith('joint') else 'dense'
  ratio=100*(1-p[name]/p[base]); orig=100*(1-p[name]/p.dense)
  rows.append(dict(kind=kind,B=B,T=T,mode=name,reference=base,n=len(ratio),median_ms=p[name].median(),median_reduction_pct=ratio.median(),min_reduction_pct=ratio.min(),max_reduction_pct=ratio.max(),median_reduction_vs_unpacked_dense_pct=orig.median(),faster=int((ratio>0).sum())))
pd.DataFrame(rows).to_csv(R/'timing_summary.csv',index=False)
assert len(r)==70 and len(e)==264 and len(c)==60 and len(a)==33
assert c.argmax_mismatch.sum()==0 and a.mismatch.sum()==0
assert max(c.max_logit_error.max(),c.cache_max_error.max(),a.max_logit_error.max(),a.cache_error.max(),a.causal_error.max())<1e-4
print('summary and audits passed')
