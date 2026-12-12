import pandas as pd

r = pd.read_csv("timing.csv")
a = pd.read_csv("audit.csv")
assert len(r) == 2880 and len(a) == 288
assert not r.duplicated(["seed","d","t","bits","tile","rep"]).any()
assert not a.duplicated(["seed","d","t","bits","tile","stress"]).any()
assert a.max_abs_error.notna().all() and a.max_abs_error.max() < 1e-4
m = r.groupby(["seed","d","t","bits","tile"], as_index=False).ns.median()
b = m[m.tile==0].rename(columns={"ns":"baseline_ns"})[["seed","d","t","bits","baseline_ns"]]
m = m.merge(b, on=["seed","d","t","bits"])
m["reduction_pct"] = 100*(1-m.ns/m.baseline_ns)
s = m.groupby(["d","t","bits","tile"]).agg(median_ns=("ns","median"),median_reduction_pct=("reduction_pct","median"),min_pct=("reduction_pct","min"),max_pct=("reduction_pct","max"),positive=("reduction_pct",lambda x:int((x>0).sum()))).reset_index()
s.to_csv("summary.csv",index=False)
m.to_csv("paired.csv",index=False)
print(s[(s.d==128)&(s.t==4096)].to_string(index=False))
print("Max route error:",a.max_abs_error.max())
