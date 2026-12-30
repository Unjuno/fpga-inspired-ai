"""Joint change costs for raw words, parity link and MAC registers."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (447,456):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from alternate456 import (T, Decoder, build, corpus, operands, fields, pack,
                          WIDTHS, schedule, changes, table, streams, PERMS, encoded, shortest, costs)
from order447 import transitions


def add(*parts):
    return tuple(sum(items) for items in zip(*parts))


def mac_words(data,p,gated):
    a,b = streams(*data[:2],np.tile(p,(24,1)))
    prod = a[:,None]*b
    active = (prod!=0) if gated else np.ones_like(prod,dtype=bool)
    partial = prod.reshape(-1,4,4).cumsum(1).reshape(-1,4)
    packed = (a[:,None]&255) | ((b&63)<<8) | ((prod&16383)<<14)
    v = packed.reshape(-1,16,4)
    live = active.reshape(v.shape)
    # Move the incoming change to beat zero without changing total Hamming cost.
    # Every lane must update somewhere in each calibration group.
    assert live.any(1).all()
    idx = np.maximum.accumulate(np.where(live,np.arange(16)[None,:,None],-1),axis=1)
    idx = np.where(idx<0,live.argmax(1)[:,None,:],idx)
    held = np.take_along_axis(v,idx,axis=1).reshape(-1,4)
    return held | ((partial&32767)<<28) | (active.astype(np.int64)<<43)


def fixed(data,gated):
    raw = np.stack([pack(fields(data,np.tile(p,(24,1)))).reshape(-1,24,16)
                    for p in PERMS],axis=2)
    mac = np.stack([mac_words(data,p,gated).reshape(-1,24,16,4) for p in PERMS],axis=2)
    result = add(costs(raw),*(costs(mac[...,i]) for i in range(4)))
    result[0][-1] += (mac[-1,-1,:,-1,:]>>43).sum(1)
    return result


def score(data,order,codes,gated):
    raw = changes(pack(fields(data,order)))
    link = changes(encoded(data,order,codes))
    mac = int(transitions(*data[:2],order,gated).sum())
    return raw,link,mac,raw+link+mac


def search(train,base,order,mode,gated):
    for step in range(30):
        codes = [table(w,mode,x) for w,x in zip(WIDTHS,fields(train,order))]
        current = score(train,order,codes,gated)[-1]
        if step:
            assert current<=best
        link = np.stack([encoded(train,np.tile(p,(24,1)),codes).reshape(-1,24,16)
                         for p in PERMS],axis=2)
        path,best = shortest(*add(base,costs(link)))
        nxt = PERMS[path]
        assert score(train,nxt,codes,gated)[-1]==best<=current
        if best==current:
            return order,codes,step,current
        order = nxt
    raise RuntimeError('iteration cap reached')


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed block start mode gating steps train input_bits link_bits mac_bits total schedule'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            calibration = operands(dec,train,4)
            tests = {b:operands(dec,test,b) for b in (0,2)}
            for gated in (False,True):
                base = fixed(calibration,gated)
                for start,initial in [('identity',np.tile(PERMS[0],(24,1))),('joint',schedule(seed))]:
                    for mode in ('binary','xor2','full'):
                        order,codes,steps,cost = search(calibration,base,initial,mode,gated)
                        for block,data in tests.items():
                            out.writerow([seed,block,start,mode,'both' if gated else 'dense',
                                          steps,cost,*score(data,order,codes,gated),
                                          ''.join(map(str,order.flatten()))])
                        f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
