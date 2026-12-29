"""Count value-accumulation opportunities after integer exponent rounding."""
import csv
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage93'))
from fixed_exp import T,trial,index,lookup,weights,model
from block import domains


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain bits layer lanes valid zeros dense grouped compact shared_dense shared_grouped'.split())
        for bits in (6,8,10,12):
            table = (lookup(6)*(1<<bits)).round().int()
            def norm(gaps,layer):
                w = weights(index(gaps,6,23/16),table,bits,'nearest')
                active = w!=0
                valid = gaps.isfinite()
                assert not (active&~valid).any() and active.any(-1).all()
                for lanes in (4,8,16,32):
                    def groups(mask):
                        pad = (-mask.shape[-1])%lanes
                        return T.nn.functional.pad(mask,(0,pad)).unflatten(-1,(-1,lanes)).any(-1)
                    full = groups(valid)
                    used = groups(active)
                    packed = (active.sum(-1)+lanes-1)//lanes
                    assert (packed<=used.sum(-1)).all()
                    def shared(mask):
                        return int(mask.unflatten(1,(2,2)).any(2).sum())
                    stats[layer,lanes] += T.tensor([int(valid.sum()),int((valid&~active).sum()),
                        int(full.sum()),int(used.sum()),int(packed.sum()),shared(full),shared(used)])
                return w.float()/w.sum(-1,keepdim=True)
            m = model(dense,norm)
            for domain,bs in domains().items():
                stats = {(layer,n):T.zeros(7,dtype=T.int64) for layer in range(3)
                         for n in (4,8,16,32)}
                for x,_ in bs:
                    m(x)
                for (layer,n),row in stats.items():
                    out.writerow([domain,bits,layer,n,*row.tolist()])
                f.flush()


if __name__=='__main__':
    main()
