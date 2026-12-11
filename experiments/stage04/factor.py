"""Factor exact ANF models with positive/negative Davio and Shannon decompositions.
Heuristic local cost minimization, structural hashing, complemented edges free.
"""
from anf import *
from functools import lru_cache
class DAG:
    def __init__(self,n):self.n=n;self.nodes=[None]*(n+1);self.intern={};self.anc=[0]*(n+1);self.depth=[0]*(n+1)
    def make(self,op,a,b):
        neg=0
        if op=='xor':
            if a>>1==b>>1:return (a^b)&1
            if a<2:return b^a
            if b<2:return a^b
            neg=(a^b)&1;a&=~1;b&=~1
        else:
            if a==0 or b==0 or a==(b^1):return 0
            if a==1:return b
            if b==1 or a==b:return a
        a,b=sorted((a,b));key=(op,a,b)
        if key not in self.intern:
            i=len(self.nodes);self.intern[key]=i;self.nodes.append(key);self.anc.append(self.anc[a>>1]|self.anc[b>>1]|(1<<(i-self.n-1)));self.depth.append(1+max(self.depth[a>>1],self.depth[b>>1]))
        return 2*self.intern[key]+neg
    def AND(self,a,b):return self.make('and',a,b)
    def XOR(self,a,b):return self.make('xor',a,b)
    def OR(self,a,b):return self.AND(a^1,b^1)^1
    def cost(self,a):return (self.anc[a>>1].bit_count(),self.depth[a>>1])
    def balanced(self,op,args):
        args=list(args)
        if not args:return 0 if op=='xor' else 1
        while len(args)>1:args=[self.make(op,args[i],args[i+1]) if i+1<len(args) else args[i] for i in range(0,len(args),2)]
        return args[0]
    def val(self,a,base,mask):
        vs=[0]+list(base)
        for op,u,v in self.nodes[self.n+1:]:
            x=vs[u>>1]^(mask if u&1 else 0);y=vs[v>>1]^(mask if v&1 else 0);vs.append(x&y if op=='and' else x^y)
        return vs[a>>1]^(mask if a&1 else 0)
    def export(self,a):
        active=self.anc[a>>1];nodes=[];m={i:i for i in range(self.n+1)}
        for i in range(self.n+1,len(self.nodes)):
            if (active>>(i-self.n-1))&1:
                op,u,v=self.nodes[i];m[i]=self.n+1+len(nodes);nodes.append((op,2*m[u>>1]+(u&1),2*m[v>>1]+(v&1)))
        return {'nodes':nodes,'output_literal':2*m[a>>1]+(a&1)}

def factor(poly,n):
    g=DAG(n)
    @lru_cache(None)
    def monomial(t):
        if not t:return 1
        j=t.bit_length()-1
        return g.AND(2*(j+1),monomial(t^(1<<j)))
    @lru_cache(None)
    def fit(P):
        if not P:return 0
        if 0 in P:return fit(tuple(t for t in P if t))^1
        if len(P)==1:return monomial(P[0])
        best=g.balanced('xor',[monomial(t) for t in P]);support=0
        for t in P:support|=t
        for j in range(n):
            bit=1<<j
            if not support&bit:continue
            A={t for t in P if not t&bit};B={t^bit for t in P if t&bit};C=A^B
            a=fit(tuple(sorted(A)));b=fit(tuple(sorted(B)));c=fit(tuple(sorted(C)));x=2*(j+1)
            for candidate in (g.XOR(a,g.AND(x,b)),g.XOR(c,g.AND(x^1,b)),g.OR(g.AND(x^1,a),g.AND(x,c))):
                if g.cost(candidate)<g.cost(best):best=candidate
        return best
    r=fit(tuple(sorted(poly)));return g,r

def main():
    mask,base=inputs(N);rows=[];t0=time.perf_counter()
    for fam in FAMILIES:
        for seed in NEW_SEEDS:
            truth,yt,pool,test,noise=make_target(fam,seed,base,mask)
            for d in DEGREES:
                fs=features(N,d);s=Echelon(len(fs))
                for i in pool:s.add(bitrow(int(i),fs),(yt>>int(i))&1)
                coeff=s.solve()
                if coeff is None:continue
                p=tuple(t for j,t in enumerate(fs) if coeff>>j&1);g,r=factor(p,N);val=g.val(r,base,mask);pred=polynomial_predict(coeff,fs,[mask_of(i for i in range(256) if i&t==t) for t in fs]);assert val==pred
                # independently simulate the exported live circuit (scalar).
                exported=g.export(r)
                for i in range(256):
                    v=[0]+[(i>>j)&1 for j in range(N)]
                    for op,u,w in exported['nodes']:
                        a=v[u>>1]^(u&1);b=v[w>>1]^(w&1);v.append(a&b if op=='and' else a^b)
                    o=exported['output_literal'];assert (v[o>>1]^(o&1))==((pred>>i)&1)
                c,depth=g.cost(r);assert c==len(exported['nodes']) and c<=gate_cost(coeff,fs)
                rows.append(dict(family=fam,seed=seed,degree=d,anf_gates=gate_cost(coeff,fs),factored_gates=c,depth=depth,exact=int(val==truth),under_cap=int(c<=MAX_GATES),model=json.dumps(exported,separators=(',',':'))));break
    with (HERE/'factor_raw.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    meta=dict(rows=len(rows),equivalence_checks=len(rows)*256,seconds=time.perf_counter()-t0);(HERE/'factor_checks.json').write_text(json.dumps(meta,indent=2));print(meta)
if __name__=='__main__':main()
