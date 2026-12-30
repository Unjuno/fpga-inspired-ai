"""Exhaustively verify selector bit order and packed sign embeddings."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage556'))
from lut556 import T, Net, W, V


@T.no_grad()
def main():
    for seed in range(201,207):
        T.manual_seed(seed)
        net = Net('0123','bound','hard')
        # Force all 16 two-input functions and all 16 input patterns.
        masks = T.arange(W)%16
        net.inner.copy_(((masks[:,None]>>T.arange(4))&1)*2-1)
        net.embed.weight[0].fill_(-1)
        net.embed.weight[1].fill_(1)
        x = (T.arange(16)[:,None]>>T.arange(3,-1,-1))&1
        for split in ('0123','0213','0312','1203','1302','2301'):
            net.split = list(map(int,split))
            signs = np.packbits((net.embed.weight>=0).numpy(),axis=1,bitorder='little')
            selectors = np.packbits((net.inner>=0).numpy().ravel(),bitorder='little')
            assert signs.nbytes==V*W//8 and selectors.nbytes==W//2
            lane = np.arange(W)
            branch = selectors[lane//2]>>(4*(lane%2))
            a,b,c,d = (np.unpackbits(signs[x[:,i].numpy()],axis=1,bitorder='little')
                       for i in net.split)
            choice = (branch>>(2*a+b))&1
            value = net.outer.numpy()[lane,choice,2*c+d]
            assert np.array_equal(value,net.features(x).numpy())
    print('Passed all selector masks, input patterns and six partitions.')


if __name__=='__main__':
    main()
