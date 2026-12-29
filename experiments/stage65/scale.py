"""Trade exponent range for shift-add scale resolution in one byte."""
from pathlib import Path
import copy
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage61'))
from block import T, trial, evaluate


def decode(byte,f):
    bias = 1<<(7-f)
    exponent = (byte.int()>>f)-bias
    mantissa = 1+(byte.int()% (1<<f)).float()/(1<<f)
    return mantissa*exponent.float().exp2()


def encode(scale,f):
    bias = 1<<(7-f)
    e = scale.log2().floor()
    fraction = ((scale/e.exp2()-1)*(1<<f)).ceil()
    code = (e+bias)*(1<<f)+fraction
    return code.clamp(0,255).byte(),int((code<0).sum()),int((code>255).sum())


def variant(dense,bits,group,f,counts):
    m = copy.deepcopy(dense)
    def hook(p,args):
        z = args[0]
        a = z.reshape(-1,group)
        limit = 2**(bits-1)-1
        scale = a.abs().amax(1,keepdim=True)/limit
        code,lo,hi = encode(T.where(scale==0,1.,scale),f)
        counts[0] += lo
        counts[1] += hi
        counts[2] += code.numel()
        s = decode(code,f)
        q = (a/s).round().clamp(-limit,limit)
        return ((q*s).reshape_as(z),)
    for b in m.blocks:
        b.ff.down.register_forward_pre_hook(hook)
    return m


def main():
    import csv
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    stats = {}
    for f in (0,1,2,3,4):
        codes = T.arange(256).byte()
        scales = decode(codes,f)
        assert (scales[1:]>scales[:-1]).all()
        assert T.equal(encode(scales,f)[0],codes)
        for bits in (4,6,8):
            for group in (8,32):
                key = (bits,group,f)
                stats[key] = [0,0,0]
                variants[key] = variant(dense,*key,stats[key])
    evaluate(dense,variants,ROOT/'raw.csv','bits group fraction')
    with (ROOT/'ranges.csv').open('w') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow('bits group fraction below above total'.split())
        for key,s in stats.items():
            out.writerow([*key,*s])


if __name__=='__main__':
    main()
