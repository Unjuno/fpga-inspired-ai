"""Check the 7/5 versus 6/6 split on later repository text."""
from pathlib import Path
import csv
import re
import json
import sys
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage84'))
from mixed import T,trial,capture,model


def documents():
    vocab = json.loads((trial.R/'reproduction/work/stage18/vocab.json').read_text())
    for stage in range(46,80):
        for kind in ('README.md','*.py'):
            text = '\n'.join(p.read_text() for p in sorted((ROOT.parent/f'stage{stage}').glob(kind)))
            text = text.encode('ascii','replace').decode()
            ids = [a for x in re.findall(r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]',text)
                   for a in ([vocab[x]] if x in vocab else [ord(c) for c in x])]
            n = (len(ids)-1)//96*96
            assert n>0
            yield stage,kind,T.tensor(ids[:n]).view(-1,96)


@T.no_grad()
def main():
    dense = trial.make('A',34101,'eager').eval()
    variants = {}
    for seed in range(34101,34105):
        cal = T.load(trial.R/f'input_A_{seed}.pt',weights_only=True)[:2]
        peaks = {key:np.maximum(abs(z).max((0,1)),1e-12) for key,z in capture(dense,cal).items()}
        for kb in (6,7):
            variants[seed,kb] = model(dense,peaks,kb,12-kb)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage kind seed kb vb tokens kl flips'.split())
        for stage,kind,x in documents():
            a = dense(x).double().log_softmax(-1)
            prob = a.exp()
            top = a.argmax(-1)
            for (seed,kb),m in variants.items():
                b = m(x).double().log_softmax(-1)
                kl = float((prob*(a-b)).sum())/x.numel()
                flips = int((top!=b.argmax(-1)).sum())
                out.writerow([stage,kind,seed,kb,12-kb,x.numel(),kl,flips])
            f.flush()


if __name__=='__main__':
    main()
