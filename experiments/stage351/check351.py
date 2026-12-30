"""Independent full-trajectory comparison to Stage 340 predicted tokens."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage350'))
from fused350 import T,Decoder,compile_api,MODES,corpus


@T.inference_mode()
def main(api):
    names,rows = corpus(ROOT.parent/'stage329')
    with (ROOT.parent/'stage340/raw.csv').open() as f:
        ref = {(int(r['seed']),r['mode'],r['input'],int(r['window']),int(r['step'])):
               (int(r['winner']),int(r['skip'])) for r in csv.DictReader(f) if r['path']=='kv'}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','mode','input','window','id_flips','skip_flips','skips','dense_errors'])
        for seed in (116,117,118):
            decoder = Decoder(api,seed)
            for i,name in enumerate(names):
                for mode in MODES:
                    _,dense,_ = decoder.run(rows[i:i+1],mode,'fused')
                    _,wins,skips = decoder.run(rows[i:i+1],mode,'skip')
                    assert dense==wins
                    expected = [ref[seed,mode,*name,j] for j in range(32)]
                    out.writerow([seed,mode,*name,sum(a!=w for (a,_),w in zip(expected,wins)),
                                  sum(b!=s for (_,b),s in zip(expected,skips)),sum(skips),0])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_api(tmp))
