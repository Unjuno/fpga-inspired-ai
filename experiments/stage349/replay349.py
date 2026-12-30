"""All-window trajectory audit with a tiled backbone and native heads."""
from pathlib import Path
import sys
import csv
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage348'))
from bench348 import Native,T,config,pack,corpus,MODES,build,build_head,decode


@T.inference_mode()
def main(api,output):
    names,rows = corpus(ROOT.parent/'stage329')
    with (ROOT.parent/'stage340/raw.csv').open() as f:
        expected = {(int(r['seed']),r['mode'],r['input'],int(r['window']),int(r['step'])):
                    (int(r['winner']),int(r['skip'])) for r in csv.DictReader(f) if r['path']=='kv'}
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','mode','input','window','id_flips','skip_flips','skips','first_flip','dense_errors'])
        for seed in (116,117,118):
            args = config(seed)
            step = Native(api,96,pack(args[0],96))
            for i,name in enumerate(names):
                for mode in MODES:
                    runs = [decode(output,*args,rows[i:i+1],mode,p,True,step) for p in ('dense','shared')]
                    wins,skips = runs[1][2:]
                    assert runs[0][2]==wins
                    ref = [expected[seed,mode,*name,t] for t in range(32)]
                    flips = [t for t,(k,_) in enumerate(ref) if wins[t]!=k]
                    out.writerow([seed,mode,*name,len(flips),sum(b!=k for b,(_,k) in zip(skips,ref)),
                                  sum(skips),min(flips,default=-1),0])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp),build_head(tmp))
