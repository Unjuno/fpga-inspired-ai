"""Confirm gate addressing and calibration behavior on controlled inputs."""
import numpy as np
from gates562 import address, fit, routes, select


def main():
    x = np.array([[0,0,.125,.375,0,0],[4,2,.5,.5,1,1],[16,1,.875,.25,0,1]])
    assert address(x,'context').tolist()==[0,7,11]
    assert address(x,'count').tolist()==[0,11,15]
    assert address(x,'joint').tolist()==[0,15,3]
    loss = np.square(np.arange(17)[None,:]-np.array([0,12,15])[:,None])
    table = fit(x,loss,'count',4)
    assert table[1]==loss.mean(0).argmin()
    for n,policy,kind,table in routes(x,loss):
        w = select(x,n,policy,kind,table)
        assert np.all((w>=0)&(w<=16))
        if kind!='joint':
            masked = x.copy()
            masked[:,3:5] = np.nan
            assert np.array_equal(w,select(masked,n,policy,kind,table))
        if n==565 and policy=='8':
            assert w[1]==w[2]==16
    print('Gate address, missing bin, grid and pre-network checks passed.')


if __name__=='__main__':
    main()
