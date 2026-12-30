"""Matched holdout timing against PyTorch KV with the same dense integer head."""
from pathlib import Path
import sys
import csv
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage350'))
from fused350 import T,Decoder,compile_api,MODES,corpus,decode


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    decoder = Decoder(api,116)
    names,rows = corpus(ROOT)
    paths = {
        'torch':lambda b,m:decode(api,*decoder.args,b,m,'dense',True)[:3:2],
        'fused':lambda b,m:decoder.run(b,m,'fused')[:2],
    }
    for fn in paths.values():
        fn(rows[:1],'full3')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','input','window','first','torch_ns','fused_ns','flips','first_flip'])
        for i,name in enumerate(names):
            for j,mode in enumerate(MODES):
                order = list(paths)[::1-2*((i+j)%2)]
                runs = {p:paths[p](rows[i:i+1],mode) for p in order}
                flips = [k for k,(a,b) in enumerate(zip(runs['torch'][1],runs['fused'][1])) if a!=b]
                out.writerow([mode,*name,order[0],runs['torch'][0],runs['fused'][0],len(flips),min(flips,default=-1)])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_api(tmp))
