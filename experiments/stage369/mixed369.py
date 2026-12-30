"""Switch policy from instantaneous backlog, without looking ahead at arrivals."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import csv
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage365'))
from live365 import T,Decoder,compile_native,corpus,execute,launch,Bank,choose

POLICIES = ('fixed4','ready8','cap4','pad4')


def select(policy,ready,remaining,age):
    if policy=='cap4':
        # Above three queued entries dispatch four, otherwise use width 1 or 2.
        return choose('ready4',ready,remaining,age)
    if policy=='pad4':
        # Round a three-entry tail up to four. Only pad at end of input.
        if ready==remaining==3:
            return 4
        return 4 if 4<=ready<12 else choose('ready8',ready,remaining,age)
    return choose(policy,ready,remaining,age)


def schedule(order):
    steps = {'sparse':[4500000]*16,'regular':[1400000]*16,
             'cluster':[100000]*15+[20000000],'rush':[0]*16}
    names = ['sparse','regular','cluster','rush']
    if order=='reverse':
        names.reverse()
    times = [0]
    for name in names:
        for gap in steps[name]:
            times.append(times[-1]+gap)
    return times


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    decoder = Decoder(api,116)
    _,rows = corpus(ROOT.parent/'stage352')
    with ThreadPoolExecutor(1) as a,ThreadPoolExecutor(1) as b,(ROOT/'raw.csv').open('w') as f:
        banks,pools = [Bank(),Bank()],(a,b)
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['load','rep','policy','request','arrival','launch','fill_start','fill_end',
                      'decode_start','finish','group','width','used','ready','flips'])
        for n in (1,2,4,8):
            launch(decoder,rows[:2*n],[0]*(2*n),f'fixed{n}',pools,banks)
        for rep in range(8):
            batch = rows[65*rep:65*(rep+1)]
            ref,_ = execute(decoder,batch.split(1),'greedy','direct',pools)
            for load in ('forward','reverse'):
                k = rep%4
                for policy in POLICIES[k:]+POLICIES[:k]:
                    records,wins = launch(decoder,batch,schedule(load),policy,pools,banks,select=select)
                    assert wins.shape==ref[:,:,0].shape
                    for record,flips in zip(records,(wins!=ref[:,:,0]).sum(1).tolist()):
                        out.writerow([load,rep,policy,*record,flips])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_native(tmp))
