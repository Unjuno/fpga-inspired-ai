# Stage 232 — Equal-length early and late cache windows

Run `source ../stage34/env.sh`, then
`for s in 116 117 118; do python horizon.py "$s"; done`
and `python report.py`. Use Stage 229 rollouts. Allow overrides only
during the first or final N generated positions. Update successors
throughout. Global requires the global prompt counter to be at least
two. Equal opportunities do not imply equal numbers of accepted hits.

| Gate | Window | Position matches | Prefix total | Uses | Changes |
|---|---|---:|---:|---:|---:|
|Any|First 1|5814|1418|321|148|
|Any|Last 1|5832|1471|948|39|
|Global|First 1|5807|1472|234|93|
|Global|Last 1|5832|1471|466|18|
|Any|First 4|5713|1430|1953|887|
|Any|Last 4|5832|1471|3791|188|
|Global|First 4|5801|1520|1179|475|
|Global|Last 4|5832|1471|1864|90|

Bypass scores 5,832 position matches and a prefix total of 1,471.
With global confidence the first four positions gain 49 prefix
matches but lose 31 position matches. Late settings leave both totals
unchanged despite changing some generated IDs. Many late hits simply
reproduce neural decisions. No general timing or quality advantage
follows from these small differences.
