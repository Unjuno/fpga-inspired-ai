"""Integer SiLU tables using SiLU(x) = ReLU(x) - |x| sigmoid(-|x|)."""
import csv
from pathlib import Path
import copy
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage61'))
from block import T,trial,evaluate

CODES = np.arange(-2048,2048,dtype=np.int64)
X = CODES/128
REF = X/(1+np.exp(-X))


def samples(n):
    x = np.arange(n+1)*8/n
    values = np.rint(4096*x/(1+np.exp(x))).astype(np.int64)
    assert min(values)>=0 and max(values)<2048
    return values


def table(mode,n):
    base = np.maximum(CODES,0)*32
    mag = abs(CODES)
    if mode=='full':
        return np.rint(REF*4096).astype(np.int64),4096*17
    if mode=='fold':
        x = mag/128
        return base-np.rint(4096*x/(1+np.exp(x))).astype(np.int64),2049*11
    if mode=='relu':
        return base,0
    assert n>0 and 1024%n==0
    step = 1024//n
    idx = np.minimum(mag//step,n-1)
    frac = mag%step
    y = samples(n)
    if mode=='nearest':
        value = y[idx+(2*frac>=step)]
    elif mode=='linear':
        value = (y[idx]*(step-frac)+y[idx+1]*frac+step//2)//step
    else:
        raise ValueError(mode)
    return base-np.where(mag<1024,value,0),11*(n+1)


def variant(dense,lut):
    model = copy.deepcopy(dense)
    values = T.from_numpy(lut.astype('f')/4096)
    for b in model.blocks:
        def forward(x,ff=b.ff):
            a,u = ff.pack(x).chunk(2,-1)
            idx = (128*a).round().clamp(-2048,2047).long()+2048
            return ff.down(values[idx]*u)
        b.ff.forward = forward
    return model


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    configs = [('full',0),('fold',0),('relu',0)]
    configs += [(mode,n) for mode in ('nearest','linear') for n in (8,16,32,64,128,256)]
    with (ROOT/'errors.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode intervals table_bits max_abs rmse'.split())
        for mode,n in configs:
            lut,bits = table(mode,n)
            err = lut/4096-REF
            assert lut.min()>=-65536 and lut.max()<65536
            if mode=='fold':
                np.testing.assert_array_equal(lut,table('full',0)[0])
            out.writerow([mode,n,bits,abs(err).max(),np.sqrt(np.mean(err**2))])
            variants[mode,n,bits] = variant(dense,lut)
    evaluate(dense,variants,ROOT/'raw.csv','mode intervals table_bits')


if __name__=='__main__':
    main()
