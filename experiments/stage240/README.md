# 240 — Write admission for two successors

Use Stage 239 minimum on 319 prompts × three heads. All policies fully
prefill and advance history on each of 32 generated tokens. Admit both
tier writes every step, never, on agreement with the base at the same
history, on a lookup miss, or every second/fourth step (one-based).
Agreement requires computing the full head. These are behavioral tests.

|Writes|Position matches / 30624|Uses|Changes|Mean distinct|Mean repeated 4-grams|
|---|---:|---:|---:|---:|---:|
|normal|5541|27803|9010|4.62|22.99|
|readonly|5873|15545|6364|6.69|18.53|
|agree|5546|27847|9115|4.76|22.78|
|miss|5557|27242|9083|4.79|22.70|
|half|5647|24124|8209|5.18|21.70|
|quarter|5687|23551|8019|5.42|21.20|

Total prefix length is 1,798 throughout. Readonly gains 41 matches over
the Stage 224 base. Stage 230 found the opposite direction with a single
successor. Test sensitivity to write visibility in Stage 241.

```sh
source ../stage34/env.sh
for s in 116 117 118; do python bypass.py "$s"; done
python report.py
```
