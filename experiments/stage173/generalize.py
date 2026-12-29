"""Test learned assignments on Stage 112 and count repeated full output codes."""
import csv
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
for n in (157,159,171):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from learn import T,features,fit,restore,report
from transfer_heads import examples
sys.path.insert(0,str(ROOT.parent/'stage159'))
from pack import encode,decode


def export(seed,warm):
    path = ROOT.parent/f'stage171/head_{seed}_{warm}.pt'
    centers,ids = T.load(path,weights_only=True)
    buf = centers.numpy().astype('<f4').tobytes()+encode(ids,4)
    assert len(buf)==30720
    (ROOT/f'head_{seed}_{warm}.bin').write_bytes(buf)
    c,index = load(seed,warm)
    assert T.equal(centers,c) and T.equal(ids,index)
    return c,index


def load(seed,warm):
    buf = (ROOT/f'head_{seed}_{warm}.bin').read_bytes()
    c = T.from_numpy(np.frombuffer(buf[:6144],dtype='<f4').copy()).reshape(24,16,4)
    ids = decode(buf[6144:],4).reshape(24,2048)
    return c,ids


def main():
    h,y,_ = features()
    test = list(examples())
    count = T.cat([t for _,_,t in test]).bincount(minlength=2048)
    with (ROOT/'raw.csv').open('w') as f,(ROOT/'codes.csv').open('w') as g:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed k method input tokens correct flips nll kl'.split())
        stats = csv.writer(g,lineterminator='\n')
        stats.writerow('seed warm unique_codes peak_fanout unused_centers tied_targets unreachable'.split())
        for seed in (116,117,118):
            w = fit(h,y,seed)
            for warm in (0,4):
                c,ids = export(seed,warm)
                codes,inverse,freq = ids.T.unique(dim=0,return_inverse=True,return_counts=True)
                hist = T.stack([v.bincount(minlength=16) for v in ids])
                first = T.full((len(codes),),2048).scatter_reduce_(0,inverse,T.arange(2048),reduce='amin')
                stats.writerow([seed,warm,len(codes),int(hist.max()),int((hist==0).sum()),
                                int(count[freq[inverse]>1].sum()),int(count[first[inverse]!=T.arange(2048)].sum())])
                report(out,seed,16,f'warm{warm}',test,w,restore(c,ids))
                f.flush()


if __name__=='__main__':
    main()
