# Stage 448 — RTL replay of frozen term schedules

Run `python verify448.py` after Stage 447 with Stage 445 setup. Reorder both streams offline, keeping the original reference sums. All 384 positions per mode passed Icarus checks. Every monitored count agrees with Stage 447 for joint ordering. Dense activity drops 3.640% and combined isolation plus ordering drops 7.030% against original dense. Both use the same number of beats. Stage 449 examines the missing activation selector.
