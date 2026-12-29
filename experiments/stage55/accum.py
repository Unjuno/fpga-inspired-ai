"""Word-length propagation through exact integer adder trees."""
from pathlib import Path
import sys
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage53'))
from combine import compress, trial, digits


def tree(q, bits, order):
    # Exact bounds because leaf operands are independent signed bytes.
    if order=='magnitude':
        q = np.take_along_axis(q,np.argsort(abs(q),axis=1),axis=1)
    elif order=='random':
        q = q[:,np.random.default_rng(55).permutation(q.shape[1])]
    low = np.minimum(-128*q,127*q)
    high = np.maximum(-128*q,127*q)
    x = np.random.default_rng(1).integers(-128,128,q.shape)
    value = q*x
    original = value.sum(1)
    worst = 128*(2**(bits-1)-1)*q.shape[1]
    uniform = 1+int(worst).bit_length()
    cost = fixed = level_cost = depth = 0
    while value.shape[1]>1:
        n = value.shape[1]//2
        def pair(z):
            return np.concatenate((z[:,:2*n:2]+z[:,1:2*n:2],z[:,2*n:]),axis=1)
        low,high,value = map(pair,(low,high,value))
        width = 1+np.ceil(np.log2(np.maximum(-low,high+1))).astype(int)
        assert (low>=-(1<<(width-1))).all() and (high<(1<<(width-1))).all()
        assert (value>=low).all() and (value<=high).all()
        fixed += n*len(q)*uniform
        cost += int(width[:,:n].sum())
        level_cost += n*len(q)*int(width[:,:n].max())
        depth += 1
    np.testing.assert_array_equal(value[:,0],original)
    np.testing.assert_array_equal(low[:,0],(q*np.where(q<0,127,-128)).sum(1))
    np.testing.assert_array_equal(high[:,0],(q*np.where(q<0,-128,127)).sum(1))
    return fixed,level_cost,cost,uniform,width.max(),depth


def main():
    dense = trial.make('A',34101,'eager').eval()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('ffn bits matrix order fixed level local uniform peak depth'.split())
        for width in (32,64,96,144,192):
            m = compress(dense,width)
            for bits in (4,6,8):
                mapping,_ = digits.table(bits,True,0)
                for name,p in m.named_parameters():
                    if '.ff.' not in name or p.ndim!=2:
                        continue
                    q = digits.quant(p.detach(),bits,mapping)[0].numpy()
                    for order in ('original','random','magnitude'):
                        out.writerow([width,bits,name,order,*tree(q,bits,order)])


if __name__=='__main__':
    main()
