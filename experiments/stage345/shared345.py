"""Compare shared and duplicated quantization with identical projection kernels."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage344'))
from native344 import T,setup,corpus,MODES,build,decode,cluster


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    model,(q,s,codes,inv,index) = setup(116)
    arrays = [a.byte().contiguous() for a in (codes.T,inv,index.T)]
    names,rows = corpus(ROOT.parent/'stage329')
    paths = ('dense','duplicate','shared')
    for p in paths:
        decode(api,model,q,s,arrays,rows[:1],'full3',p,shared=True)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','input','window','rep','path','elapsed_ns','head_ns','scans','skips','mismatches'])
        for rep in range(6):
            order = paths if rep<3 else paths[::-1]
            k = rep%3
            for i in range(0,len(rows),8):
                for mode in MODES:
                    runs = {p:decode(api,model,q,s,arrays,rows[i:i+1],mode,p,shared=True)
                            for p in order[k:]+order[:k]}
                    assert runs['duplicate'][3]==runs['shared'][3]
                    assert sum(runs['shared'][3])>0
                    for p,(elapsed,head,wins,skips) in runs.items():
                        errors = sum(a!=b for a,b in zip(wins,runs['dense'][2]))
                        assert errors==0
                        out.writerow([mode,*names[i],rep,p,elapsed,head,32-sum(skips),sum(skips),errors])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
