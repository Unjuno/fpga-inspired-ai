"""Round the scaled products before writing a signed 16-bit memory."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage164'))
from align import T,features,read_head,products,align


def narrow(table,bits,width):
    shift = bits+15-width
    rounded = (table+(1<<(shift-1)))>>shift
    assert int(rounded.abs().max())<(1<<(width-1))
    return rounded,shift


def main():
    _,_,test = features()
    q,s,ids = read_head()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('bits width input tokens changed changed_float peak max_integer_error'.split())
        for key,x,_ in test:
            counts = {(b,w):[0,0,0,0] for b in (6,8,10,12) for w in (10,12,14,16)}
            for a in x.split(128):
                table,scale,_ = products(a,q,s,'token')
                idx = ids[:,None,:].expand(-1,len(a),-1)
                base = (table*scale).gather(2,idx).sum(0).argmax(1)
                for b in (6,8,10,12):
                    full,_ = align(table,s,b)
                    total = full.gather(2,idx).sum(0,dtype=T.int32)
                    best = total.argmax(1)
                    for width in (10,12,14,16):
                        rounded,r = narrow(full,b,width)
                        score = rounded.gather(2,idx).sum(0,dtype=T.int32)
                        delta = int(((score<<r)-total).abs().max())
                        assert delta<=24*(1<<(r-1))
                        top = score.argmax(1)
                        v = counts[b,width]
                        v[0] += int((top!=best).sum())
                        v[1] += int((top!=base).sum())
                        v[2] = max(v[2],int(rounded.abs().max()))
                        v[3] = max(v[3],delta)
            for (b,width),v in counts.items():
                out.writerow([b,width,key,len(x),*v])
            f.flush()


if __name__=='__main__':
    main()
