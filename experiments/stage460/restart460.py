"""Choose among multiple starts by calibration cost alone, test on longer traces."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage458'))
from combined458 import (T, Decoder, build, corpus, operands, fields, WIDTHS, table,
                         fixed, search, score, schedule, PERMS)


def candidates(cal,seed):
    rng = np.random.default_rng(seed)
    base = fixed(cal,True)
    joint = schedule(seed)
    codes = [table(w,'full',x) for w,x in zip(WIDTHS,fields(cal,joint))]
    yield 'prior',joint,codes,0,score(cal,joint,codes,True)[-1]
    starts = [('identity',np.tile(PERMS[0],(24,1))),('joint',joint)]
    starts.extend((f'random{i}',PERMS[rng.integers(24,size=24)]) for i in range(8))
    for name,initial in starts:
        yield name,*search(cal,base,initial,'full',True)


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f, (ROOT/'starts.csv').open('w') as g:
        out = csv.writer(f,lineterminator='\n')
        log = csv.writer(g,lineterminator='\n')
        out.writerow('seed block policy start positions input_bits link_bits mac_bits total'.split())
        log.writerow('seed start steps train schedule'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            pool = list(candidates(operands(dec,train,4),seed))
            for name,order,_,steps,cost in pool:
                log.writerow([seed,name,steps,cost,''.join(map(str,order.flatten()))])
            policies = {'prior':pool[0], 'identity':pool[1], 'joint':pool[2],
                        'best2':min(pool[1:3],key=lambda r:r[-1]),
                        'best10':min(pool[1:],key=lambda r:r[-1])}
            for block in (1,3,4,5):
                data = operands(dec,test,block,512)
                assert len(data[0])==512
                for policy,(name,order,codes,_,_) in policies.items():
                    out.writerow([seed,block,policy,name,len(data[0]),*score(data,order,codes,True)])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
