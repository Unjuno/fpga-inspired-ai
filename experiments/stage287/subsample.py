"""Compare compact sign tags at a fixed four-anchor capacity."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage284'))
from tags import Tagged,T,run,MODES

POLICIES = ('stride8','stride16','stride24','stride32','stride48','stride96',
            'first16','first32','random16','random32')


class Compact(Tagged):
    def __init__(self,policy,n):
        super().__init__('sign4',n)
        size = int(''.join(c for c in policy if c.isdigit()))
        if policy.startswith('stride'):
            self.channels = T.arange(0,96,96//size)
        elif policy.startswith('first'):
            self.channels = T.arange(size)
        else:
            self.channels = T.randperm(96,generator=T.Generator().manual_seed(287))[:size]
        assert len(self.channels)==size
        self.tags = T.zeros(n,4,size,dtype=T.int32)

    def signature(self,seq,hidden):
        return (hidden[:,self.channels]>=0).int()


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]),ROOT,POLICIES,Compact)
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==643*len(MODES)*len(POLICIES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,policy,bounds,candidates,checks,skips,rescued,tries,cost\n'+''.join(parts))
