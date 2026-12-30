"""Compare fully self-fed traces under small-alphabet and periodic inputs."""
import csv
from pathlib import Path
import random
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage258'))
from audit import MODES,Trace,evaluate,rank
from guard import T


def stress():
    rng = random.Random(261)
    names,rows = [],[]
    for size in (2,3,4):
        for i in range(96):
            names.append((f'uniform{size}',i))
            rows.append([rng.randrange(size) for _ in range(96)])
    for period in (2,3,5):
        for i in range(96):
            pattern = rng.sample(range(256),period)
            seq = (pattern*48)[:96]
            for j in rng.sample(range(1,54),4):
                seq[j] = rng.randrange(256)
            names.append((f'period{period}',i))
            rows.append(seq)
    return names,T.tensor(rows)


def run(seed):
    jobs = []
    def create(prompt,mode):
        state = Trace(prompt,mode)
        jobs.append(state)
        return state
    with tempfile.TemporaryDirectory() as tmp:
        evaluate(seed,Path(tmp),MODES,create,rank=rank,dataset=stress)
        with (Path(tmp)/f'rows_{seed}.csv').open() as f:
            rows = list(csv.reader(f))
    assert len(rows)==len(jobs)==576*4
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for i in range(0,len(rows),2):
            before,after = jobs[i].trace,jobs[i+1].trace
            assert len(before)==len(after)==32
            diff = [j for j,((a,_),(b,_)) in enumerate(zip(before,after)) if a!=b]
            out.writerow([seed,rows[i][1].split('_')[0],*rows[i][2:4],len(diff),
                          diff[0] if diff else 32,
                          sum(a!=b for (_,a),(_,b) in zip(before,after)),
                          rows[i][5],rows[i+1][5]])


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==1152 for p in parts)
        (ROOT/'raw.csv').write_text('seed,depth,input,window,token_diff,first_diff,path_diff,correct,ctx_correct\n'+''.join(parts))
