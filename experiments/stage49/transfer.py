"""Evaluate frozen static compaction on repository text written after training."""
import csv
import json
from pathlib import Path
import re
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage48'))
import compact
from compact import T, trial


def documents():
    vocab = json.loads((trial.R/'reproduction/work/stage18/vocab.json').read_text())
    for i in range(35,46):
        folder = ROOT.parent/f'stage{i}'
        for kind in ('README.md','*.py'):
            text = '\n'.join(p.read_text() for p in sorted(folder.glob(kind)))
            text = text.encode("ascii","replace").decode()
            ids = [a for x in re.findall(r'[A-Za-z_]+|[0-9]+|[^A-Za-z_0-9]',text)
                   for a in ([vocab[x]] if x in vocab else [ord(c) for c in x])]
            tokens = T.tensor(ids)
            n = (len(ids)-1)//96*96
            assert n and tokens.max()<2048
            yield i,kind,[(tokens[:n].view(-1,96),tokens[1:n+1].view(-1,96))]


@T.no_grad()
def main():
    model = trial.make('A',34101,'eager').eval()
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    layers = [b.ff.down for b in model.blocks]
    samples = {p:[] for p in layers}
    def capture(p,args):
        samples[p].append(args[0].flatten(0,1))
    handles = [p.register_forward_pre_hook(capture) for p in layers]
    for x,_ in cal:
        model(x)
    for h in handles:
        h.remove()
    docs = list(documents())
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('stage kind tokens removed rule seed nll'.split())
        for removed in (0,48,96):
            for seed in range(-1,10 if removed else 0):
                m = compact.copy.deepcopy(model)
                gen = T.Generator().manual_seed(seed+100)
                if removed:
                    for i,p in enumerate(layers):
                        score = T.cat(samples[p]).square().mean(0).view(-1,8).sum(1)
                        if seed!=-1:
                            score = T.rand(24,generator=gen)
                        keep = T.ones(24,dtype=T.bool)
                        keep[score.topk(removed//8,largest=False).indices] = False
                        idx = T.where(keep.repeat_interleave(8))[0]
                        m.blocks[i].ff = compact.Narrow(model.blocks[i].ff,idx)
                for stage,kind,batches in docs:
                    rule = 'dense' if not removed else 'static' if seed==-1 else 'random'
                    out.writerow([stage,kind,batches[0][0].numel(),removed,rule,seed,
                                  trial.b.evaluate(m,batches)])


if __name__=='__main__':
    main()
