"""Separate buffer overlap from access to a second logical CPU."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import sys
import os
import csv
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage362'))
from native362 import NativeSlot,compile_native
from pipe359 import T,execute,Decoder,corpus


def pin(cpu):
    os.sched_setaffinity(0,{cpu})
    assert os.sched_getaffinity(0)=={cpu}


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    allowed = sorted(os.sched_getaffinity(0))
    assert len(allowed)>=2
    decoder = Decoder(api,116)
    _,rows = corpus(ROOT.parent/'stage352')
    arms = [(p,n) for p in ('serial','pingpong','dual') for n in (1,2)]
    with ThreadPoolExecutor(1) as a, ThreadPoolExecutor(1) as b, (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow(['rep','path','cpus','producer','consumer','elapsed_ns','fill_ns','decode_ns',
                         'overlap_ns','cpu_ns','first_ns','flips'])
        for rep in range(12):
            i = rep%len(allowed)
            j = (i+1)%len(allowed)
            start = 64*(rep%8)
            groups = rows[start:start+64].split(4)
            k = rep%6
            reference = None
            for path,n in arms[k:]+arms[:k]:
                ids = allowed[i],allowed[i if n==1 else j]
                a.submit(pin,ids[0]).result()
                b.submit(pin,ids[1]).result()
                execute(decoder,groups[:2],'greedy',path,(a,b),slot_type=NativeSlot)
                wins,stats = execute(decoder,groups,'greedy',path,(a,b),slot_type=NativeSlot)
                if reference is None:
                    reference = wins
                flips = int((wins!=reference).sum())
                assert flips==0
                writer.writerow([rep,path,n,*ids,*stats,flips])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(compile_native(tmp))
