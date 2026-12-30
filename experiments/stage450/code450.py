"""Fit independent low-transition parity bits for a 32-bit head link."""
import csv
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent/'stage445'))
from vectors445 import T, Decoder, corpus, build, operands, streams

WIDTHS = (8,6,6,6,6)
MODES = ('binary','gray','magnitude','xor2','xor3','full')


def table(width, mode, samples):
    values = np.arange(1 << width)
    if mode == 'binary':
        return values
    if mode == 'gray':
        return values ^ (values >> 1)
    if mode == 'magnitude':
        sign = 1 << (width-1)
        # Reserve negative zero for the most negative two's complement value.
        return np.where(values < sign, values, sign | ((-values) & (sign-1)))
    limit = {'xor2':2,'xor3':3,'full':width}[mode]
    masks = values[(values != 0) & (np.bitwise_count(values) <= limit)]
    parity = np.bitwise_count(values[:,None] & masks) % 2
    delta = samples ^ np.r_[0,samples[:-1]]
    costs = np.bincount(delta,minlength=len(values)) @ parity
    span = {0}
    code = np.zeros_like(values)
    for j in np.argsort(costs,kind='stable'):
        m = int(masks[j])
        if m in span:
            continue
        code |= parity[:,j].astype(np.int64) * len(span)
        span.update([v ^ m for v in span])
        if len(span) == len(values):
            break
    assert len(span) == len(values)
    return code


def lanes(dec, rows, block):
    x,q,_ = operands(dec,rows,block)
    a,b = streams(x,q)
    return [a & 255, *(b.T & 63)]


def measure(encoded, widths):
    data = flags = 0
    for x,w in zip(encoded,widths):
        d = np.bitwise_count(x ^ np.r_[0,x[:-1]]).astype(int)
        toggle = d > w-d+1
        flags += int(toggle.sum())
        data += int(np.where(toggle,w-d,d).sum())
        state = np.bitwise_xor.accumulate(toggle.astype(int))
        sent = x ^ (state*((1<<w)-1))
        assert np.array_equal(sent ^ (state*((1<<w)-1)),x)
        assert np.array_equal(np.bitwise_count(sent ^ np.r_[0,sent[:-1]]),np.where(toggle,w-d,d))
    return data,flags


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f, (ROOT/'maps.csv').open('w') as g:
        out = csv.writer(f,lineterminator='\n')
        maps = csv.writer(g,lineterminator='\n')
        out.writerow('seed block mode scheme wires beats data flags'.split())
        maps.writerow('seed mode lane codes'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            calibration = lanes(dec,train,4)
            tests = {b:lanes(dec,test,b) for b in (0,2)}
            for mode in MODES:
                codes = [table(w,mode,x) for w,x in zip(WIDTHS,calibration)]
                for i,c in enumerate(codes):
                    assert np.array_equal(np.sort(c),np.arange(len(c)))
                    maps.writerow([seed,mode,i,bytes(c.astype('uint8')).hex()])
                for block,values in tests.items():
                    enc = [c[x] for c,x in zip(codes,values)]
                    word = sum(x<<shift for x,shift in zip(enc,(0,8,14,20,26)))
                    plain = int(np.bitwise_count(word ^ np.r_[0,word[:-1]]).sum())
                    for scheme,wires,(data,flags) in [
                        ('plain',32,(plain,0)),('word',33,measure([word],[32])),
                        ('lane',37,measure(enc,WIDTHS))]:
                        out.writerow([seed,block,mode,scheme,wires,len(word),data,flags])


if __name__ == '__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
