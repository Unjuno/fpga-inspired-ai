"""Check the fitted schedule against Icarus for dense and gated MACs."""
import sys
from pathlib import Path
import tempfile
import csv
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage447'))
from order447 import T,Decoder,build,corpus,operands,check


@T.inference_mode()
def main(api,path):
    assert T.get_num_threads()==1
    _,rows=corpus(ROOT.parent/'stage364')
    with (ROOT.parent/'stage447'/'orders.csv').open() as f:
        params=list(csv.DictReader(f))
    with (ROOT/'raw.csv').open('w') as f:
        wr=csv.writer(f,lineterminator='\n')
        wr.writerow('seed block mode beats taken x_bits w_bits product_bits acc_bits enable_bits'.split())
        for seed in (116,117,118):
            dec=Decoder(api,seed)
            order=np.array([[int(r[k]) for k in 'abcd'] for r in params
                            if r['order']=='joint' and int(r['seed'])==seed])
            assert order.shape==(24,4)
            for block in (0,2):
                for r in check(path,*operands(dec,rows,block),order,('dense','both')):
                    wr.writerow([seed,block,*r])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp),Path(tmp))
