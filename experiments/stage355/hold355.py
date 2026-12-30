"""Transfer frozen tile choices to 160 disjoint Stage 352 windows."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage354'))
from bench354 import T,Decoder,build,corpus,STREAMS,rollout
from batch353 import MODES

CHOICE = {1:48,2:32,4:96,8:32}


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    decoder = Decoder(api,116)
    _,rows = corpus(ROOT.parent/'stage352')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['streams','start','mode','tile','prefill_ns','decode_ns','elapsed_ns','flips','single_flips'])
        for mode in MODES:
            single = []
            for n in STREAMS:
                tiles = [-1,0,CHOICE[n]]
                for tile in tiles:
                    rollout(decoder,rows[:n],tile,mode)
                for start in range(408,568,n):
                    group = rows[start:start+n]
                    k = (start//n)%3
                    results = {w:rollout(decoder,group,w,mode) for w in tiles[k:]+tiles[:k]}
                    if n==1:
                        single.append(results[-1][2])
                    target = T.cat(single[start-408:start-408+n],1)
                    for w,(pre,dec,wins) in results.items():
                        flips = int((wins!=results[-1][2]).sum())
                        assert not flips
                        out.writerow([n,start,mode,w,pre,dec,pre+dec,flips,int((wins!=target).sum())])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
