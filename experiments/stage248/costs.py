"""Count full and pair scans on each policy's own greedy trace."""
from pathlib import Path
import csv
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage245'))
from mapping import Mapped, both, rank, evaluate

MODES = ('add','5','6','7','8')


class Trace(Mapped):
    def __init__(self,prompt,mode):
        super().__init__(prompt,mode)
        self.scans = 0

    def observe(self,token,base,generated):
        _,n,b,m = self.pair()
        if b>=0 and (n,m)!=(1,1):
            self.scans += 1
        super().observe(token,base,generated)


def run(seed):
    traces = []
    def create(prompt,mode):
        state = Trace(prompt,mode)
        traces.append(state)
        return state

    with tempfile.TemporaryDirectory() as tmp:
        evaluate(seed,Path(tmp),MODES,create,rank=rank,dataset=both)
        with (Path(tmp)/f'rows_{seed}.csv').open() as f:
            rows = list(csv.reader(f))
    with (ROOT.parent/'stage245/raw.csv').open() as f:
        previous = [r for r in csv.reader(f) if r[0]==str(seed) and r[1] in MODES]
    assert rows==previous and len(rows)==len(traces)==643*len(MODES)
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for row,state in zip(rows,traces):
            mode = row[1]
            full = 32-int(row[-2])
            pairs = state.scans
            clocks = 2*(63+31)+3336*full+408*pairs
            clear = 64 if mode=='add' else 1<<int(mode)
            out.writerow([*row[:4],full,pairs,32-full-pairs,clocks,clocks+clear])


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==3215 for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,full,pairs,single,mask_cycles,scrub_cycles\n'+''.join(parts))
