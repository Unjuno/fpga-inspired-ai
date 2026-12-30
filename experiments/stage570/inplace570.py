"""Use the writable count gather as output and compact non-bypassed rows."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage569'))
from rom569 import T, ROM, main


def inplace(net,x,p,w,sparse):
    if sparse:
        idx = (w!=16).nonzero().flatten()
        if not len(idx):
            return p
        a = w[idx,None]
        q = net(x[idx]).double().softmax(-1)
        p[idx] = p[idx].mul_(a).add_(q.mul_(16-a)).div_(16)
    else:
        q = net(x).double().softmax(-1)
        p.mul_(w[:,None]).add_(q.mul_(16-w[:,None])).div_(16)
    return p


if __name__=='__main__':
    main(ROOT,ROM,inplace,batches=(32,256))
