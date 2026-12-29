"""Per-block implementation mapping on the restored stage 34 workload."""
import itertools
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / 'stage34'))
import trial

T = trial.T
T.set_num_threads(1)


def model(seed, route):
    m = trial.make('A', seed, 'eager')
    for i, mode in enumerate(route):
        block = m.blocks[i]
        if mode == 'S':
            block.ff = trial.b.FF(block.ff)
        elif mode == 'C':
            m.blocks[i] = trial.s.CP(block)
    return m.train()


def run(seed, route, micro, batches, test):
    m = model(seed, route)
    opt = T.optim.AdamW(m.parameters(), lr=.002, weight_decay=.01, fused=True)
    times, losses = [], []
    for i, (x, y) in enumerate(batches):
        start = time.perf_counter_ns()
        opt.zero_grad(set_to_none=True)
        opt.param_groups[0]['lr'] = .002*(1-.5*i/len(batches))
        loss, _ = trial.s.backward(m, x, y, micro)
        T.nn.utils.clip_grad_norm_(m.parameters(), 1., foreach=True)
        opt.step()
        times.append(time.perf_counter_ns()-start)
        losses.append(loss)
    nll = trial.b.evaluate(m, test)
    weights = T.cat([p.detach().flatten() for p in m.parameters()])
    fresh = model(seed, route)
    _, saved = trial.s.backward(fresh, *batches[0], micro, True)
    grad = T.cat([p.grad.flatten() for p in fresh.parameters()])
    return dict(seed=seed, route=route, micro=micro, saved=max(saved),
                ns=times, losses=losses, nll=nll), weights, grad


def main():
    test = T.load(trial.R/'test.pt', weights_only=True)
    with (ROOT/'raw.jsonl').open('w') as f:
        for seed in range(34101, 34105):
            batches = T.load(trial.R/f'input_A_{seed}.pt', weights_only=True)
            _, w0, g0 = run(seed, 'EEE', 12, batches, test)
            jobs = [(''.join(r), 12) for r in itertools.product('ESC', repeat=3)]
            jobs += [(r*3, m) for r in 'ESC' for m in (4, 6)]
            random.Random(seed).shuffle(jobs)
            for route, micro in jobs:
                row, w, g = run(seed, route, micro, batches, test)
                row.update(weight_max=float((w-w0).abs().max()),
                           grad_rel=float((g-g0).norm()/g0.norm()))
                print(json.dumps(row, allow_nan=False), file=f, flush=True)


if __name__ == '__main__':
    main()
