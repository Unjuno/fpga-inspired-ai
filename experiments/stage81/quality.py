"""Measure KV quantization separately from reversible bus coding."""
import copy
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage80'))
from bus import T,trial,capture,encode,decode
from block import evaluate


def model(dense,peaks,bits,kind):
    m = copy.deepcopy(dense)
    limit = (1<<(bits-1))-1
    for i,b in enumerate(m.blocks):
        scales = [T.from_numpy(peaks[i,k]).view(1,2,1,24)/limit for k in 'KV']
        def project(x,offset,original=b.att.project,scales=scales):
            q,k,v = original(x,offset)
            def fake(z,s):
                return (z/s).round().clamp(-limit,limit)*s
            return q,fake(k,scales[0]) if 'K' in kind else k,fake(v,scales[1]) if 'V' in kind else v
        b.att.project = project
    return m


@T.no_grad()
def check(m,x,peaks):
    def empty():
        return [tuple(T.empty(len(x),2,x.shape[1],24) for _ in 'KV') for b in m.blocks]
    full,incremental = empty(),empty()
    ref = m(x,caches=full)
    logits = []
    for t in range(x.shape[1]):
        logits.append(m(x[:,t:t+1],caches=incremental,offset=t))
    got = T.cat(logits,1)
    print('max incremental logit difference',float((got-ref).abs().max()))
    for i,pair in enumerate(incremental):
        for kind,z in zip('KV',pair):
            s = T.from_numpy(peaks[i,kind]).view(1,2,1,24)/127
            codes = (z/s).round().numpy().astype('i1')
            for mode in ('twos','sign','gray'):
                data = encode(codes,mode)
                flips = np.bitwise_count(data[:,:,1:]^data[:,:,:-1])>4
                flags = np.pad(np.cumsum(flips,axis=2)%2,((0,0),(0,0),(1,0),(0,0))).astype('u1')
                mask = flags*255
                recovered = decode((data^mask)^mask,mode)
                np.testing.assert_array_equal(recovered,codes)
                T.testing.assert_close(T.from_numpy(recovered)*s,z,rtol=0,atol=0)


def main():
    dense = trial.make('A',34101,'eager').eval()
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    peaks = {key:np.maximum(abs(z).max((0,1)),1e-12) for key,z in capture(dense,cal).items()}
    variants = {(bits,kind):model(dense,peaks,bits,kind)
                for bits in (4,6,8) for kind in ('K','V','KV')}
    check(variants[8,'KV'],cal[0][0][:2,:32],peaks)
    evaluate(dense,variants,ROOT/'raw.csv','bits kind')


if __name__=='__main__':
    main()
