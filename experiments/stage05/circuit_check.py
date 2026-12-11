"""Use Stage 4 factorization on recovered (including incorrectly recovered) models."""
from experiment import *
from projection import M,N,FS,F,ROWS
sys.path.insert(0,str(P/'synthesis'))
from factor import factor, gate_cost
from run import inputs
import pandas as pd

def run():
    a=pd.read_csv(P/'raw.csv');a=a[(a.n==192)&(a.p==.1)&(a.method=='selected')&a.family.isin(['sparse2','dense2'])];b=pd.read_csv(P/'projection_raw.csv');b=b[(b.n==192)&(b.p==.2)&(b.method=='projection')];results=[];t=time.perf_counter();mask,base=inputs(8)
    for tag,df in [('selected10',a),('projection20',b)]:
        for _,r in df.iterrows():
            c=int(r.coef);poly=[mon for j,mon in enumerate(FS) if c>>j&1];g,root=factor(poly,8);out=g.export(root);p=predict(ROWS,c);assert g.val(root,base,mask)==sum(int(v)<<i for i,v in enumerate(p));
            for i,y in enumerate(p):
                v=[0]+[(i>>j)&1 for j in range(8)]
                for op,u,w in out['nodes']:
                    av=v[u>>1]^(u&1);bv=v[w>>1]^(w&1);v.append(av&bv if op=='and' else av^bv)
                o=out['output_literal'];assert (v[o>>1]^(o&1))==int(y)
            cost,depth=g.cost(root);before=gate_cost(c,FS);assert cost==len(out['nodes']) and cost<=before
            results.append(dict(group=tag,family=r.get('family','dense2'),seed=int(r.seed),exact=int(r.get('full_exact',r.get('exact',0))),direct_gates=before,factored_gates=cost,depth=depth,model=json.dumps(out,separators=(',',':'))))
    write('circuits.csv',results)
    # Structured corruption aliases a different degree <=2 function. No decoder can distinguish without extra assumptions.
    aliases=[]
    for seed in range(32):
        rng=np.random.default_rng(90000+seed);truth,c=target(8,FS,ROWS,'dense2',rng);mon=FS[9+seed%28];altered=truth^((np.arange(256)&mon)==mon).astype(np.uint8);ix=np.random.default_rng(91000+seed).permutation(256)[:192];q,r=solve(ROWS[ix],altered[ix],len(FS));assert r==37 and q==c^(1<<FS.index(mon));pr=predict(ROWS,q);assert int(np.sum(pr!=truth))==64;aliases.append(dict(seed=seed,train_corruption=int(np.sum(altered[ix]!=truth[ix])),fits_observed=int(np.array_equal(pr[ix],altered[ix])),full_clean_acc=float(np.mean(pr==truth)),alternative_exact=int(np.array_equal(pr,altered))))
    write('structured_noise.csv',aliases)
    info=dict(circuits=len(results),scalar_equivalence_checks=len(results)*256,structured_aliases=len(aliases),seconds=time.perf_counter()-t);(P/'circuit_checks.json').write_text(json.dumps(info,indent=2));print(info,flush=True)
if __name__=='__main__':run()
