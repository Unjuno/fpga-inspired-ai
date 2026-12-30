# 259 — Filter overlapping successor evidence

Keep Stage 257 depth six. Once a length qualifies, greedily take
disjoint equal-length intervals from oldest or newest first. Reduce
the survivors in chronological order. Context covers the matched IDs,
transition adds the successor. Long filters contexts only above length
two. All uses every endpoint after qualification.

|Selection|Earlier matches|Newer matches|Prefix|Uses|Mean repeated 4-grams|
|---|---:|---:|---:|---:|---:|
|all_context|5932|5401|2998|27132|19.31|
|old_long|5932|5401|2998|24798|19.31|
|new_long|5932|5365|2992|20740|19.25|
|old_context|5926|5366|2998|23565|19.35|
|new_context|5896|5375|2992|19268|19.22|
|all_transition|5924|5401|2998|27189|19.31|
|old_transition|5885|5366|2950|26265|19.36|
|new_transition|5682|5211|2881|19103|18.70|

Both directions achieve maximum cardinality in 49,140 checks on
nonempty 12-bit masks across gaps 2–7. They retain different evidence.
Newest-first transition filtering loses 432 matches versus all_transition
even though repeated four-grams decline.

```sh
source ../stage34/env.sh
python check.py
for s in 116 117 118; do python disjoint.py "$s"; done
python disjoint.py
python ../stage257/summary.py
```
