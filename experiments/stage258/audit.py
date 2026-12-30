"""Check every emitted token and scan path on paired spacing rollouts."""
import csv
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage257'))
from spacing import Spaced,both,evaluate,rank

MODES = ('6_1','6_context','32_1','32_context')


class Trace(Spaced):
    def __init__(self,prompt,mode):
        super().__init__(prompt,mode)
        self.trace = []

    def observe(self,token,base,generated):
        a,n,b,m = self.pair()
        path = 'full' if a<0 or n==m==1 else 'single' if b<0 else 'pair'
        self.trace.append((token,path))
        super().observe(token,base,generated)


def run(seed):
    jobs = []
    def create(prompt,mode):
        state = Trace(prompt,mode)
        jobs.append(state)
        return state
    with tempfile.TemporaryDirectory() as tmp:
        evaluate(seed,Path(tmp),MODES,create,rank=rank,dataset=both)
        with (Path(tmp)/f'rows_{seed}.csv').open() as f:
            rows = list(csv.reader(f))
    with (ROOT.parent/'stage257/raw.csv').open() as f:
        assert rows==[r for r in csv.reader(f) if r[0]==str(seed) and r[1] in MODES]
    assert len(rows)==len(jobs)==643*4
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for i in range(0,len(rows),2):
            before,after = jobs[i].trace,jobs[i+1].trace
            assert len(before)==len(after)==32
            counts = [sum(p==path for _,p in seq) for seq in (before,after)
                      for path in ('full','pair','single')]
            out.writerow([seed,rows[i][1].split('_')[0],*rows[i][2:4],
                          sum(a!=b for (a,_),(b,_) in zip(before,after)),
                          sum(a!=b for (_,a),(_,b) in zip(before,after)),*counts])


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==1286 for p in parts)
        (ROOT/'raw.csv').write_text('seed,depth,input,window,token_diff,path_diff,full,pair,single,ctx_full,ctx_pair,ctx_single\n'+''.join(parts))
