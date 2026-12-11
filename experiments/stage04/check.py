"""Independent exhaustive check: 3-bit inputs, <=2 arbitrary binary gates."""
from run import *
from itertools import combinations_with_replacement
m,b=inputs(3)
def arbitrary(a,c,tt):return sum(((tt>>(((a>>i)&1)|(((c>>i)&1)<<1)))&1)<<i for i in range(8))
base=(0,m)+b;reachable=set(base)|{m^v for v in base};first=set(arbitrary(a,c,tt) for a,c in combinations_with_replacement(base,2) for tt in range(16));reachable|=first
for u in first:
    vals=base+(u,)
    reachable.update(arbitrary(a,c,tt) for a,c in combinations_with_replacement(vals,2) for tt in range(16))
exact=normal=0;worst=0
for y in range(256):
    opt=min((v^y).bit_count() for v in reachable)
    wide=search(m,y,b,m,max_gates=2,width=1000);small=search(m,y,b,m,max_gates=2,width=12)
    assert wide[1]==opt;exact+=1
    normal+=small[1]==opt;worst=max(worst,small[1]-opt)
# Ensure observed-label masking: changing every held-out target bit leaves selected model unchanged.
rng=np.random.default_rng(44444);mask,base=inputs(8);leak=0
for j in range(32):
    obs=mask_of(rng.choice(256,64,replace=False));truth=mask_of(rng.choice(256,128,replace=False));a=search(obs,truth,base,mask);c=search(obs,truth^(mask^obs),base,mask)
    assert a==c;leak+=1
meta=dict(reachable_functions=len(reachable),wide_beam_matches=exact,normal_beam_matches=normal,maximum_excess_train_errors=worst,heldout_label_invariance_checks=leak)
(HERE/'checks.json').write_text(json.dumps(meta,indent=2));print(meta,flush=True)
