"""Build the original evaluation tokens from a complete Git checkout."""
from pathlib import Path
import subprocess
import re
import json
import numpy as np

ROOT = Path(__file__).resolve().parent
COMMIT = '2bb8e0092fd44654eb169cefb2fb858e787a3118'


def git(*args):
    return subprocess.check_output(['git',*args],cwd=ROOT.parents[1]).decode()


def main():
    vocab = json.loads(git('show',COMMIT+':experiments/stage34/reproduction/work/stage18/vocab.json'))
    arrays = {}
    for stage in range(228,240):
        folder = f'experiments/stage{stage}'
        names = git('ls-tree','--name-only',COMMIT,folder+'/').splitlines()
        for kind in ('README.md','*.py'):
            paths = sorted(p for p in names if Path(p).match(kind))
            text = '\n'.join(git('show',COMMIT+':'+p) for p in paths)
            text = text.encode('ascii','replace').decode()
            ids = [a for x in re.findall(r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]',text)
                   for a in ([vocab[x]] if x in vocab else [ord(c) for c in x])]
            n = (len(ids)-1)//96*96
            assert n>0 and min(ids)>=0 and max(ids)<2048
            arrays[f'{stage}_{kind}'] = np.asarray(ids[:n],dtype=np.uint16).reshape(-1,96)
    print(sum(a.size for a in arrays.values()))
    np.savez_compressed(ROOT/'tokens.npz',**arrays)


if __name__=='__main__':
    main()
