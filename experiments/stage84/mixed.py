"""Hold total KV code bits fixed and vary the split."""
import sys
from pathlib import Path
import copy
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage80'))
from bus import T,trial,capture
from block import evaluate


def model(dense,peaks,kb,vb):
    m = copy.deepcopy(dense)
    for i,b in enumerate(m.blocks):
        params = []
        for kind,bits in zip('KV',(kb,vb)):
            limit = (1<<(bits-1))-1
            scale = T.from_numpy(peaks[i,kind]).view(1,2,1,24)/limit
            params.append((scale,limit))
        def project(x,offset,original=b.att.project,params=params):
            q,k,v = original(x,offset)
            def fake(z,s,limit):
                return (z/s).round().clamp(-limit,limit)*s
            return q,fake(k,*params[0]),fake(v,*params[1])
        b.att.project = project
    return m


def main():
    dense = trial.make('A',34101,'eager').eval()
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    peaks = {key:np.maximum(abs(z).max((0,1)),1e-12) for key,z in capture(dense,cal).items()}
    variants = {}
    for total in (8,10,12,14,16):
        for kb in range(3,10):
            vb = total-kb
            if 3<=vb<=9:
                variants[total,kb,vb,18*total] = model(dense,peaks,kb,vb)
    evaluate(dense,variants,ROOT/'raw.csv','budget kb vb bytes_per_token')


if __name__=='__main__':
    main()
