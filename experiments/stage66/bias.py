"""Calibration-only exponent bias selection for one-byte metadata."""
import csv
from pathlib import Path
import sys
import copy
ROOT = Path(__file__).resolve().parent
for stage in (62,65):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from order import calibrate
from scale import encode,decode,T,trial,evaluate


def roundtrip(a,limit,f,offset):
    scale = a.abs().amax(1,keepdim=True)/limit
    unit = 2.**offset
    byte,lo,hi = encode(T.where(scale==0,1.,scale/unit),f)
    s = decode(byte,f)*unit
    return (a/s).round().clamp(-limit,limit)*s,lo,hi


def choose(z,bits,group,f):
    a = z.reshape(-1,group)
    limit = (1<<(bits-1))-1
    def objective(offset):
        y,_,_ = roundtrip(a,limit,f,offset)
        return float((y-a).square().mean()),abs(offset)
    return min(range(-12,5),key=objective)


def make(dense,bits,group,f,offsets,stats):
    m = copy.deepcopy(dense)
    for b,offset in zip(m.blocks,offsets):
        def hook(p,args,offset=offset):
            z = args[0]
            a = z.reshape(-1,group)
            y,lo,hi = roundtrip(a,(1<<(bits-1))-1,f,offset)
            stats[0] += lo
            stats[1] += hi
            stats[2] += len(a)
            return (y.reshape_as(z),)
        b.ff.down.register_forward_pre_hook(hook)
    return m


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    samples,_ = calibrate(dense)
    variants = {}
    stats = {}
    for bits in (4,8):
        for group in (8,32):
            for f in (4,5,6):
                for policy in ('zero','fit'):
                    offsets = tuple(choose(z,bits,group,f) if policy=='fit' else 0 for z in samples)
                    key = (bits,group,f,policy,*offsets)
                    stats[key] = [0,0,0]
                    variants[key] = make(dense,bits,group,f,offsets,stats[key])
    fields = 'bits group fraction policy offset0 offset1 offset2'
    evaluate(dense,variants,ROOT/'raw.csv',fields)
    with (ROOT/'ranges.csv').open('w') as file:
        out = csv.writer(file,lineterminator='\n')
        out.writerow(fields.split()+['below','above','total'])
        for key,s in stats.items():
            out.writerow([*key,*s])


if __name__=='__main__':
    main()
