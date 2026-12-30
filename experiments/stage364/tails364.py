"""Check padded tail groups, slot reuse and output order on new documents."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage362'))
from native362 import NativeSlot,compile_native
from pipe359 import T,Decoder,execute,corpus,MODES


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    names,rows = corpus(ROOT)
    with ThreadPoolExecutor(1) as a, ThreadPoolExecutor(1) as b, (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['seed','mode','streams','path','windows','padding','elapsed_ns','first_ns',
                      'same_batch_flips','single_flips','tail_flips'])
        for seed in (116,117,118):
            decoder = Decoder(api,seed)
            for mode in MODES:
                for n in (1,4,8):
                    pad = -len(rows)%n
                    padded = T.cat((rows,rows[-1:].expand(pad,-1)))
                    groups = padded.split(n)
                    for path in ('direct','pingpong','dual'):
                        kwargs = {} if path=='direct' else {'slot_type':NativeSlot}
                        result,stats = execute(decoder,groups,mode,path,(a,b),**kwargs)
                        ordered = result.transpose(1,2).reshape(-1,32)
                        assert T.equal(ordered[len(rows):],ordered[len(rows)-1:len(rows)].expand(pad,-1))
                        actual = ordered[:len(rows)]
                        if path=='direct':
                            serial = actual
                            if n==1:
                                single = actual
                        same = int((actual!=serial).sum())
                        assert not same
                        diff = actual!=single
                        out.writerow([seed,mode,n,path,len(names),pad,stats[0],stats[-1],same,
                                      int(diff.sum()),int(diff[-(len(rows)%n):].sum()) if pad else 0])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_native(tmp))
