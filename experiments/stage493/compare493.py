"""Compare each decision against model traces, retaining flow-level delay."""
from pathlib import Path
import csv
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage492'))
from ends492 import dispatcher, MODES
from integrated490 import simulate, trial, PATTERNS
from replay488 import SEEDS, TB


def main(path):
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('pattern seed reserve mode flow jobs cycles peak stalls skips max_skip wait_sum p95 worst changed'.split())
        for mode in MODES:
            words = []
            rows = []
            for pattern in PATTERNS:
                for seed in SEEDS:
                    ref,trace = [],[]
                    list(trial(pattern,seed,1,'rr',ref))
                    policy = 'lock' if mode=='lock' else 'rr'
                    stats = list(trial(pattern,seed,1,policy,trace))
                    assert [v[5] for v in trace]==[v[5] for v in ref]
                    changed = sum(a[6]!=b[6] for a,b in zip(ref,trace))
                    for row in stats:
                        row[3] = mode
                        rows.append([*row,changed])
                    words.append(1<<36)
                    for req,a,b,service,grant,issue,job in trace:
                        words.append(req<<34 | a<<24 | b<<14 | service<<13 | grant<<11 | issue<<10 | job)
            (path/'trace.hex').write_text(''.join(f'{v:010x}\n' for v in words))
            simulate(path,dispatcher(mode),TB.replace('N',str(len(words))))
            out.writerows(rows)
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
