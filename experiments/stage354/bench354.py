"""Matched greedy runs, rotating the execution order within each group."""
from pathlib import Path
import sys
import tempfile
import csv
from time import perf_counter_ns
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage353'))
from batch353 import T,build,Decoder,TILES,STREAMS,corpus,run,prefill,blocked


def rollout(decoder,group,tile,mode='greedy',clock=perf_counter_ns):
    n = len(group)
    bans = T.zeros(n,2048,dtype=T.uint8)
    wins = T.empty(32,n,dtype=T.int32)
    tokens = group.T.int().contiguous()
    start = clock()
    kv,y = prefill(decoder,group)
    middle = clock()
    for t in range(32):
        if mode=='full3':
            bans.zero_()
            for j,history in enumerate(wins[:t].T.tolist()):
                for token in blocked(history,3,32):
                    bans[j,token] = 1
        ids = tokens[63+t] if mode=='reference' or not t else wins[t-1]
        run(decoder,tile,63+t,ids,kv,y,bans,wins[t])
    end = clock()
    return middle-start,end-middle,wins


@T.inference_mode()
def bench(api):
    assert T.get_num_threads()==1
    decoder = Decoder(api,116)
    names,rows = corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['streams','batch','rep','tile','prefill_ns','decode_ns','elapsed_ns','id_flips'])
        for n in STREAMS:
            for w in TILES:
                rollout(decoder,rows[:n],w)
            for rep in range(6):
                for b in range(6):
                    group = rows[80*b:80*b+n]
                    k = (b+rep)%6
                    trials = {w:rollout(decoder,group,w) for w in TILES[k:]+TILES[:k]}
                    for w,(pref,dec,wins) in trials.items():
                        flips = int((wins!=trials[-1][2]).sum())
                        assert flips==0
                        out.writerow([n,b,rep,w,pref,dec,pref+dec,flips])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        bench(build(tmp))
