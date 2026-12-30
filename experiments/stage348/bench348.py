"""Paired, rotated end-to-end rollout benchmark with a common dense head."""
from pathlib import Path
import sys
import csv
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (344,347):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from tiles347 import T,setup,backbone,corpus,MODES,WIDTHS,pack,cache,advance,build
from native344 import build as build_head,decode


class Native:
    def __init__(self,api,width,weights):
        self.api,self.width,self.weights = api,width,weights
        self.kv,self.state = cache()
        self.out = T.empty(1,96)

    def __call__(self,model,seq,unused):
        if seq.size(1)==64:
            return backbone(model,seq,self.state)
        advance(self.api,self.width,self.weights,model,seq[0,-1],seq.size(1)-1,self.kv,self.out)
        return self.out


def config(seed):
    model,(q,s,codes,inv,index) = setup(seed)
    assert codes.shape==(21,128) and index.shape==(24,2048) and inv.shape==(2048,)
    assert T.equal(codes[:,inv],index[:21]) and index.min()>=0 and index.max()<16
    return model,q,s,[a.byte().contiguous() for a in (codes.T,inv,index.T)]


@T.inference_mode()
def main(api,output):
    assert T.get_num_threads()==1
    args = config(116)
    names,rows = corpus(ROOT.parent/'stage329')
    paths = {0:backbone,**{w:Native(api,w,pack(args[0],w)) for w in WIDTHS}}
    order = list(paths)
    for p in paths.values():
        decode(output,*args,rows[:1],'full3','dense',True,p)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','input','window','rep','width','elapsed_ns','head_ns','flips'])
        for rep in range(len(paths)):
            for i in range(0,len(rows),8):
                for mode in MODES:
                    results = {w:decode(output,*args,rows[i:i+1],mode,'dense',True,paths[w])
                               for w in order[rep:]+order[:rep]}
                    for w,(elapsed,head,wins,_) in results.items():
                        if w:
                            assert wins==results[1][2]
                        flips = sum(a!=b for a,b in zip(wins,results[0][2]))
                        out.writerow([mode,*names[i],rep,w,elapsed,head,flips])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp),build_head(tmp))
