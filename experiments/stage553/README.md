# Stage 553 — Alternate address regions at five job spans

Run `python span553.py` and `python report553.py`. Interleave chunks from the two Stage 551 halves at 1, 2, 4, 8 or 16 jobs per stream. Each job retains all four words, and the same permutation applies to the response and refusal draws. This varies ordering while preserving the sampled services per stream. A short chunk may contain no late reads. Span 16 reproduces Stage 551.

| Mean µs | 1 | 2 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|---:|
|Once|11.669|11.785|11.725|11.714|11.687|
|Wide 64|12.050|12.116|12.050|12.027|11.923|
|Tight 64|12.463|12.420|12.236|12.154|12.108|
|Bypass|11.603|11.747|11.650|11.607|11.591|

Across all eight tested policies bypass leads each column at 100 MHz. Wide 64 is the best reversible policy on the pooled mean, recording 164 wins and 865 losses against once in 1280 cases. The script prints every policy. Spans share draws and should not be treated as independent samples.
