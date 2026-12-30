"""Combine independent seed runs and report pooled metrics."""
from pathlib import Path
import csv
from collections import defaultdict
ROOT = Path(__file__).resolve().parent


def collect(root,keys,header,n):
    parts = [(root/f'rows{k}.csv').read_text() for k in keys]
    assert all(len(p.splitlines())==n for p in parts)
    (root/'raw.csv').write_text(header+'\n'+''.join(parts))


if __name__=='__main__':
    collect(ROOT,[116,117,118],'seed,budget,policy,classes,words,dataset,input,tokens,correct,nll',792)
    groups = defaultdict(list)
    with (ROOT/'raw.csv').open() as f:
        for r in csv.DictReader(f):
            groups[r['budget'],r['policy'],r['dataset']].append(r)
    for key,rows in groups.items():
        tokens = sum(int(r['tokens']) for r in rows)
        accuracy = sum(int(r['correct']) for r in rows)/tokens
        loss = sum(float(r['nll']) for r in rows)/tokens
        print(*key,sorted(set(int(r['classes']) for r in rows)),f'{accuracy:.2%} {loss:.3f}')
