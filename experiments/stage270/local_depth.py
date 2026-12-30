"""Keep the shortlist capacity fixed while trading banks for local depth."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage269'))
from partition import run,T

SETTINGS = [(k,str(ways)) for k in (16,32,64) for ways in (1,2,4,8)]


def local(keys,k,mode):
    ways = int(mode)
    banks = k//ways
    top = keys.reshape(*keys.shape[:2],-1,banks).topk(ways+1,dim=2).values
    ids = (-top[:,:,:ways].flatten(2))%2048
    return ids,top[:,:,ways].amax(2)//2048


def collect(root,settings):
    parts = [(root/f'rows_{s}.csv').read_text() for s in (116,117,118)]
    assert all(len(p.splitlines())==2*len(settings) for p in parts)
    (root/'raw.csv').write_text('seed,dataset,k,layout,tokens,skips,absent,words\n'+''.join(parts))


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]),ROOT,SETTINGS,local)
    else:
        collect(ROOT,SETTINGS)
