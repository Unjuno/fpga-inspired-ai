"""Table plus fixed-point Newton updates for RMSNorm."""
from pathlib import Path
import sys
import csv
import copy
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage92'))
from exp2 import T,trial,evaluate

UNIT = 1<<16


def table(address,layout):
    n = 1<<address
    mid = (T.arange(n,dtype=T.float64)+.5)/n
    if layout=='uniform':
        x = 1+3*mid
    elif layout=='split':
        x = T.where(mid<.5,1+2*mid,4*mid)
    else:
        raise ValueError(layout)
    return (UNIT*x.rsqrt()).round().long()


def core(x,rom,layout,steps):
    # x is Q16 on [1,4). All products widen before rounding.
    n = len(rom)
    if layout=='uniform':
        idx = ((x-UNIT)*n)//(3*UNIT)
    else:
        idx = T.where(x<2*UNIT,((x-UNIT)*(n//2))>>16,(x*(n//4))>>16)
    y = rom[idx]
    for _ in range(steps):
        y2 = (y*y+UNIT//2)>>16
        xy2 = (x*y2+UNIT//2)>>16
        y = (y*(3*UNIT-xy2)+UNIT)>>17
    return y


def approximate(z,rom,layout,steps):
    mant,e = T.frexp(z)
    scale = (e-1)>>1
    x = T.ldexp(mant,e-2*scale)
    code = (x*UNIT).round().long().clamp(UNIT,4*UNIT-1)
    y = core(code,rom,layout,steps)
    return T.ldexp(y.float(),-16-scale)


def variant(dense,addr,layout,steps,selection='all'):
    m = copy.deepcopy(dense)
    rom = table(addr,layout)
    for name,module in m.named_modules():
        if not isinstance(module,type(m.norm)):
            continue
        if selection!='all' and name.split('.')[-1]!=selection:
            continue
        def forward(x,norm=module):
            z = x.square().mean(-1,keepdim=True)+1e-5
            out = x*approximate(z,rom,layout,steps)
            return out if norm.fold else out*norm.g
        module.forward = forward
    return m


def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    x = T.arange(UNIT,4*UNIT)
    with (ROOT/'errors.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('entries layout steps max_relative mean_relative worst_code'.split())
        for addr in (3,5,7):
            for layout in ('uniform','split'):
                rom = table(addr,layout)
                for steps in (0,1,2):
                    y = core(x,rom,layout,steps)
                    err = (y.double()/UNIT*(x.double()/UNIT).sqrt()-1).abs()
                    assert (y>0).all() and err.max()<.1
                    key = len(rom),layout,steps
                    out.writerow([*key,float(err.max()),float(err.mean()),int(x[err.argmax()])])
                    variants[key] = variant(dense,addr,layout,steps)
    evaluate(dense,variants,'entries layout steps',ROOT/'raw.csv')


if __name__=='__main__':
    main()
