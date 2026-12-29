"""Synchronous simulation of the feed-forward cells used in these experiments."""
import numpy as np


def simulate(net,q,latency):
    # Time index t is the instant before edge t. Every DFF delays by one index.
    x = np.random.default_rng(60).integers(-128,128,(1024,16))
    x = np.vstack((x,np.where(q<0,127,-128),np.where(q<0,-128,127),np.zeros_like(q)))
    bits = np.unpackbits(x.astype(np.uint8),axis=1,bitorder='little').T
    vals = dict(zip(net['ports']['data']['bits'],np.pad(bits.astype(int),((0,0),(0,latency)))))
    vals.update({'0':np.zeros(len(x)+latency,dtype=int),'1':np.ones(len(x)+latency,dtype=int)})
    pins = {'SB_DFF':'Q','SB_CARRY':'CO','SB_LUT4':'O'}
    drivers = {c['connections'][pins[c['type']]][0]:c for c in net['cells'].values() if c['type']!='$scopeinfo'}
    def bit(w):
        if w not in vals:
            c = drivers[w]
            def get(pin):
                return bit(c['connections'][pin][0])
            if c['type']=='SB_DFF':
                assert c['connections']['C']==net['ports']['clk']['bits']
                vals[w] = np.roll(get('D'),1)
                vals[w][0] = 0
            elif c['type']=='SB_CARRY':
                vals[w] = ((get('I0')+get('I1')+get('CI'))>=2).astype(int)
            else:
                idx = sum(get('I'+str(i))<<i for i in range(4))
                vals[w] = (int(c['parameters']['LUT_INIT'],2)>>idx)&1
        return vals[w]
    y = sum(bit(w)<<i for i,w in enumerate(net['ports']['result']['bits']))
    np.testing.assert_array_equal(y[latency:],(x@q)&65535)
