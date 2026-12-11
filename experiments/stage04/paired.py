"""Matched follow-up: original beam vs GF(2)+factoring on the same new seeds."""
from factor import *
import pandas as pd
mask,base=inputs(N);factor_rows=pd.read_csv(HERE/'factor_raw.csv');anf_rows=pd.read_csv(HERE/'anf_raw.csv');rows=[]
for fam in ('shallow','mux','overlap','shared','parity6'):
    for seed in NEW_SEEDS:
        truth,yt,pool,test,noise=make_target(fam,seed,base,mask);testmask=mask_of(test)
        for n in ((32,128) if fam=='parity6' else (128,)):
            obs=mask_of(pool[:n]);m,e,c,s,l,dt=timed_search(obs,yt,base,mask);pred=evaluate(m,base,mask)
            a=anf_rows[(anf_rows.family==fam)&(anf_rows.seed==seed)&(anf_rows.n==n)&(anf_rows.selected==1)].iloc[0]
            fc=factor_rows[(factor_rows.family==fam)&(factor_rows.seed==seed)].iloc[0]
            rows.append(dict(family=fam,seed=seed,n=n,beam_acc=1-((pred^truth)&testmask).bit_count()/128,beam_exact=int(pred==truth),beam_gates=len(m.gates),beam_candidates=c,beam_seconds=dt,anf_acc=float(a.test_acc),anf_exact=int(a.full_exact),factored_gates=int(fc.factored_gates if n==128 else a.gate_upper)))
pd.DataFrame(rows).to_csv(HERE/'paired_raw.csv',index=False)
print(pd.DataFrame(rows).groupby(['family','n']).agg(beam_accuracy=('beam_acc','median'),beam_exact=('beam_exact','sum'),beam_gates=('beam_gates','median'),anf_accuracy=('anf_acc','median'),anf_exact=('anf_exact','sum'),factored=('factored_gates','median')).to_string())
