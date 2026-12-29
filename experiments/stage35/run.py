"""Static activation scheduling for dense tanh networks."""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import itertools
import time
from pathlib import Path

import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

BATCH = 128
SHAPES = {
    "uniform": (64,) + (64,) * 8 + (10,),
    "mixed": (64, 128, 32, 128, 32, 64, 128, 32, 64, 10),
}


def plan(d, cuts):
    # Persistent checkpoints form a stack. Replay fills the free suffix.
    segments = list(itertools.pairwise((0, *cuts, len(d)-1)))
    live = peak = extra = 0
    for a, b in segments:
        # Forward uses alternating scratch for adjacent unsaved outputs.
        # Allocate the endpoint first, then two temporary buffers as needed.
        scratch = max((d[i] + (d[i-1] if i > a+1 else 0)
                       for i in range(a+1, b)), default=0)
        live += d[b]
        peak = max(peak, live + max(scratch, sum(d[a+1:b])))
        extra += sum(d[i-1]*d[i] for i in range(a+1, b))
    return segments, peak, extra


def select(d, cap, policy):
    n = len(d)-1
    if policy == "full":
        options = [tuple(range(1, n))]
    elif policy == "periodic":
        options = [tuple(range(k, n, k)) for k in range(1, n+1)]
    else:
        options = itertools.chain.from_iterable(
            itertools.combinations(range(1, n), k) for k in range(n))
    feasible = []
    for cuts in options:
        _, peak, extra = plan(d, cuts)
        for m in (128, 64, 32, 16):
            if peak*m*4 <= cap:
                feasible.append((-m, extra, peak, cuts))
    neg, extra, peak, cuts = min(feasible)
    return -neg, cuts, peak, extra


def layer(x, w, out, last):
    np.matmul(x, w, out=out)
    if not last:
        np.tanh(out, out=out)
    return out


def backward(x, y, weights, grads, segments, arena):
    m = len(x)
    top = 0
    saved = [x]

    def view(offset, width):
        return arena[offset*m:(offset+width)*m].reshape(m, width)

    for a, b in segments:
        endpoint = view(top, weights[b-1].shape[1])
        top += endpoint.shape[1]
        z = saved[-1]
        for i in range(a, b):
            width = weights[i].shape[1]
            if i == b-1:
                out = endpoint
            elif (i-a) % 2:
                out = view(len(arena)//m-width, width)
            else:
                out = view(top, width)
            z = layer(z, weights[i], out, i == len(weights)-1)
        saved.append(endpoint)

    delta = z - z.max(axis=1, keepdims=True)
    np.exp(delta, out=delta)
    delta /= delta.sum(axis=1, keepdims=True)
    delta[np.arange(m), y] -= 1
    delta /= BATCH
    for a, b in reversed(segments):
        end = saved.pop()
        values = [saved[-1]]
        cursor = top
        for i in range(a, b-1):
            buf = view(cursor, weights[i].shape[1])
            values.append(layer(values[-1], weights[i], buf, False))
            cursor += buf.shape[1]
        values.append(end)
        for i in reversed(range(a, b)):
            if i < len(weights)-1:
                delta *= 1 - values[i-a+1]**2
            grads[i] += values[i-a].T @ delta
            if i:
                delta = delta @ weights[i].T
        top -= end.shape[1]


def train(d, seed, data, choice):
    m, cuts, peak, _ = choice
    segments = plan(d, cuts)[0]
    arena = np.empty(m*peak, dtype=np.float32)
    rng = np.random.default_rng(seed)
    weights = [rng.normal(0, (2/(a+b))**.5, (a,b)).astype('f')
               for a,b in itertools.pairwise(d)]
    x, test, y, labels = data
    batches = rng.integers(len(x), size=(101, BATCH))
    for step, indices in enumerate(batches):
        if step == 1:
            start = time.perf_counter()
        grads = [np.zeros_like(w) for w in weights]
        for ids in indices.reshape(-1, m):
            backward(x[ids], y[ids], weights, grads, segments, arena)
        for w, g in zip(weights, grads):
            w -= .12*g
    ms = (time.perf_counter()-start)*10
    for w in weights[:-1]:
        test = np.tanh(test @ w)
    return ms, np.mean((test @ weights[-1]).argmax(1) == labels), weights


def main():
    x, y = load_digits(return_X_y=True)
    with Path(__file__).with_name("raw.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow("shape seed cap_kib policy micro cuts bytes replay_mac_per_sample ms accuracy max_weight_diff".split())
        for name, d in SHAPES.items():
            for seed in range(5):
                data = train_test_split((x/16).astype('f'), y, stratify=y,
                                        random_state=seed, test_size=.25)
                _, _, ref = train(d, seed, data, select(d, 10**6, "full"))
                jobs = list(itertools.product((96, 160, 224), ("full", "periodic", "search")))
                np.random.default_rng(seed).shuffle(jobs)
                for cap, policy in jobs:
                    choice = select(d, cap*1024, policy)
                    m, cuts, peak, extra = choice
                    ms, acc, weights = train(d, seed, data, choice)
                    diff = max(abs(w-r).max() for w,r in zip(weights,ref))
                    writer.writerow([name,seed,cap,policy,m,"-".join(map(str,cuts)),
                                     m*peak*4,extra,ms,acc,diff])


if __name__ == "__main__":
    main()
