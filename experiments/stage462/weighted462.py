"""Schedule the frozen head using physical load proxies from placement one."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage461'))
from route461 import T, Decoder, build, corpus, operands, frozen
from combined458 import (PERMS, pack, fields, mac_words, encoded, costs, shortest,
                         add, streams, score)


def weights(seed,place,key):
    with (ROOT.parent/'stage461/raw.csv').open() as f:
        rows = [r for r in csv.DictReader(f)
                if int(r['seed'])==seed and int(r['placement'])==place]
    expected = [('x',32),('bus',32)]+[(f'mac.lane[{i}].{v}',w) for i in range(4)
                for v,w in zip(('a','b','product','acc','e1'),(8,6,14,15,1))]
    assert [(r['signal'],int(r['bit'])) for r in rows]==[(k,i) for k,w in expected for i in range(w)]
    return np.array([int(r[key]) for r in rows])


def popcount(w):
    padded = np.pad(w,(0,-len(w)%8))
    bits = np.unpackbits(np.arange(256,dtype=np.uint8)[:,None],axis=1,bitorder='little')
    lut = padded.reshape(-1,8) @ bits.T
    return lambda x: sum(t[(x>>(8*i))&255] for i,t in enumerate(lut))


def candidates(data,codes):
    orders = [np.tile(p,(24,1)) for p in PERMS]
    mac = np.stack([mac_words(data,p,True).reshape(-1,24,16,4) for p in PERMS],axis=2)
    raw = np.stack([pack(fields(data,o)).reshape(-1,24,16) for o in orders],axis=2)
    bus = np.stack([encoded(data,o,codes).reshape(-1,24,16) for o in orders],axis=2)
    return [raw,bus]+[mac[...,i] for i in range(4)]


def optimize(words,w):
    parts = np.split(w,[32,64,108,152,196])
    node,edge,wrap = add(*(costs(x,popcount(v)) for x,v in zip(words,parts)))
    for x,v in zip(words[2:],parts[2:]):
        node[-1] += (x[-1,-1,:,-1]>>43)*v[-1]
    path,value = shortest(node,edge,wrap)
    return PERMS[path],value


def bits(x,width):
    diff = x ^ np.r_[0,x[:-1]]
    buf = diff.astype('<u8').view('u1').reshape(-1,8)
    return np.unpackbits(buf[:,:((width+7)//8)],axis=1,bitorder='little')[:,:width].sum(0,dtype=np.int64)


def replay(data,order,codes):
    a,b = streams(*data[:2],order)
    prod = a[:,None]*b
    partial = prod.reshape(-1,4,4).cumsum(1).reshape(-1,4)
    assert np.array_equal(partial[3::4].reshape(data[2].shape),data[2])
    counts = [bits(pack(fields(data,order)),32),bits(encoded(data,order,codes),32)]
    for i in range(4):
        live = prod[:,i]!=0
        counts.extend([bits(a[live],8),bits(b[live,i],6),bits(prod[live,i],14),
                       bits(partial[:,i],15),bits(np.r_[live.astype(int),0],1)])
    result = np.concatenate(counts)
    assert result.sum()==score(data,order,codes,True)[-1]
    return result


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f, (ROOT/'orders.csv').open('w') as g:
        out = csv.writer(f,lineterminator='\n')
        log = csv.writer(g,lineterminator='\n')
        out.writerow('seed block policy placement changes sinks wires'.split())
        log.writerow('seed policy cost schedule'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            cal = operands(dec,train,4)
            initial,codes = frozen(seed,cal)
            words = candidates(cal,codes)
            policies = {'equal':np.ones(240,dtype=int),'sinks':weights(seed,1,'sinks'),
                        'wires':weights(seed,1,'wires')}
            orders = {'prior':initial}
            for policy,w in policies.items():
                order,value = optimize(words,w)
                assert replay(cal,order,codes)@w==value<=replay(cal,initial,codes)@w
                orders[policy] = order
                log.writerow([seed,policy,value,''.join(map(str,order.flatten()))])
            for block in (1,3,4,5):
                data = operands(dec,test,block,512)
                for policy,order in orders.items():
                    counts = replay(data,order,codes)
                    for p in (1,2,3):
                        out.writerow([seed,block,policy,p,counts.sum(),
                                      counts@weights(seed,p,'sinks'),counts@weights(seed,p,'wires')])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
