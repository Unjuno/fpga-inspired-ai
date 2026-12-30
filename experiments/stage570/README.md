# Stage 570 — Reuse the gathered count buffer for output

Run `python inplace570.py`. Keep Stage 569 lookup. Consume the writable gathered probabilities in place for both paths. Only gather and scatter non-skipped rows in the sparse path. The underlying ROM must not alias the output. Compare full/sparse ratios under the Stage 568 protocol.

| Policy | Batch | 329 ratio | 364 ratio |
|---|---:|---:|---:|
|Five weights|32|1.010×|1.028×|
|Five weights|256|1.200×|1.173×|
|8/16 override|32|1.396×|1.415×|
|8/16 override|256|2.354×|2.424×|

At batch 256 both policies show a larger paired benefit than at 32. No top-1 flips occurred. The batch 32 override has small probability differences between full and compacted execution (maximum 3.19e−7 rounded up). Neural matrix shapes vary after selection. The other cases agree exactly. Times across separate stages are sensitive to load and allocator behavior.
