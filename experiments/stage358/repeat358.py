"""Repeat the noisy two-stream trial using thread CPU and wall clocks."""
from pathlib import Path
import sys
import tempfile
import csv
from time import perf_counter_ns,thread_time_ns
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage354'))
from bench354 import T,Decoder,build,corpus,STREAMS,rollout


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    decoder = Decoder(api,116)
    _,rows = corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['clock','tile','batch','rep','first','separate_ns','shared_ns','separate_bytes','shared_bytes','flips'])
        for clock in (perf_counter_ns,thread_time_ns):
            n = 2
            for w in (16,32,48,96):
                for tile in (-w,w):
                    rollout(decoder,rows[:n],tile)
                for rep in range(12):
                    for i in range(6):
                        group = rows[80*i:80*i+n]
                        order = (w,-w) if (rep+i)%2 else (-w,w)
                        trials = {tile:rollout(decoder,group,tile,clock=clock) for tile in order}
                        flips = int((trials[w][2]!=trials[-w][2]).sum())
                        assert not flips
                        volume = 31*3*82944*4
                        out.writerow([clock.__name__,w,i,rep,order[0],trials[-w][1],trials[w][1],n*volume,volume,flips])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp,('-DSEPARATE_CONTROL',)))
