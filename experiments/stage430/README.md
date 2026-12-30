# Stage 430 — Checking ownership across interrupted traffic

Run `python check430.py` here with Stage 424 dependencies. The script
imports the RTL generators from Stages 428 and 431. Reuse Stage 424's
five traffic patterns, three seeds and two logical capacities. For each
run reset after prefixes of 3, 17, 129, 1024 and 1900 vector cycles per
frame, then run the complete original frames. Reset cancels pending
requests and feedback. External events are checked against Python.

The monitor walks all live FIFO chains and then exactly virgin minus used
free nodes. Every index below virgin must occur exactly once. Higher
indices must be absent. The bypass bitmap variant instead checks that
the free map is exactly the complement of the live nodes. No pointer
after a tail or unused free successor is required to be initialized.

All three variants passed 470,787 vector cycles in aggregate including
540 reset edges and 147,141 admissions. Identical stimuli repeat across
variants. Cycles, resets and admissions cover the extended vectors.
Full exchanges and singleton replacements count only the original drained
frames for comparison with Stage 424. This finite simulation cannot
prove safety for all traces.
