"""Absorb width into the ROM to bypass mean division in RMSNorm."""
import copy
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage102'))
from rsqrt import T,trial,evaluate,UNIT


def quant(x,bits):
    limit = (1<<(bits-1))-1
    peak = x.abs().amax(-1,keepdim=True)
    exponent = T.where(peak>0,(peak/limit).log2().ceil(),0.).int()
    assert int(exponent.min())>=-24 and int(exponent.max())<=100
    q = T.ldexp(x,-exponent).round().clamp(-limit,limit).int()
    return q,exponent


def gain_rom():
    mid = (T.arange(32,dtype=T.float64)+.5)/32
    z = T.where(mid<.5,1+2*mid,4*mid)
    return (UNIT*(.75/z).sqrt()).round().long()


def gain(s,rom,steps):
    # 96 = 128 * 3/4. Normalize s/128 into [1,4) with an even exponent.
    _,e = T.frexp(s.double())
    shift = (e-1-7)>>1
    delta = 16-7-2*shift
    right = (-delta).clamp_min(0)
    z = ((s<<delta.clamp_min(0))+((1<<right)>>1))>>right
    z = z.clamp(UNIT,4*UNIT-1)
    idx = T.where(z<2*UNIT,(z-UNIT)>>12,z>>13)
    y = rom[idx]
    for _ in range(steps):
        # y approximates sqrt(0.75/z). y' = y*(3 - 4*z*y^2/3)/2.
        # Use a fixed multiplier for 4/3 in Q18.
        y2 = (y*y+UNIT//2)>>16
        zy2 = (z*y2+UNIT//2)>>16
        corr = (zy2*349525+(1<<17))>>18
        y = (y*(3*UNIT-corr)+UNIT)>>17
    return T.ldexp(y.float(),-16-shift)


def normalized(x,bits,mode,rom):
    q,e = quant(x,bits)
    if mode=='fp':
        z = T.ldexp(q.float(),e)
        return z*T.rsqrt(z.square().mean(-1,keepdim=True)+1e-5)
    s = q.square().sum(-1,keepdim=True)
    eps = T.ldexp(T.full_like(s,96e-5,dtype=T.float64),-2*e).round().long()
    s = (s+eps).clamp_min(1)
    if mode=='exact':
        r = (96/s.double()).sqrt().float()
    else:
        r = gain(s,rom,int(mode))
    return q.float()*r


def model(dense,bits,mode):
    m = copy.deepcopy(dense)
    rom = gain_rom()
    for norm in m.modules():
        if isinstance(norm,type(m.norm)):
            def forward(x,module=norm):
                z = normalized(x,bits,mode,rom)
                return z if module.fold else z*module.g
            norm.forward = forward
    return m


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {(b,m):model(dense,b,m) for b in (6,8,10,12) for m in ('fp','exact','0','1')}
    evaluate(dense,variants,'bits mode',ROOT/'raw.csv')


if __name__=='__main__':
    main()
