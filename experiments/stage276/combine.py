"""Cross local shortlist depth with learned placement at fixed capacity."""
from pathlib import Path
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage271'))
from coloring import calibration,place,T,run,collect

SETTINGS = [(32,f'{ways}_{mode}') for ways in (1,2,4,8) for mode in ('low','stripe','graph')]


def fit(seed):
    top = calibration(seed)
    order = (-np.bincount(top.ravel(),minlength=2048)).argsort(kind='stable')
    edges = np.zeros((2048,2048),dtype=np.int32)
    np.add.at(edges,(top[:,:,None],top[:,None,:]),1)
    maps = {}
    for ways in (1,2,4,8):
        b = 32//ways
        maps[f'{ways}_low'] = np.arange(2048).reshape(-1,b).T.flatten()
        maps[f'{ways}_stripe'] = order.reshape(-1,b).T.flatten()
        maps[f'{ways}_graph'] = place(order,edges,b)
    return {k:T.tensor(v) for k,v in maps.items()}


if __name__=='__main__':
    if len(sys.argv)>1:
        seed = int(sys.argv[1])
        maps = fit(seed)
        def select(keys,k,mode):
            w = int(mode.split('_')[0])
            top = keys[:,:,maps[mode]].reshape(*keys.shape[:2],k//w,-1).topk(w+1).values
            return (-top[:,:,:,:w].flatten(2))%2048,top[:,:,:,w].amax(2)//2048
        run(seed,ROOT,SETTINGS,select)
    else:
        collect(ROOT,SETTINGS)
