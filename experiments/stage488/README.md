# Stage 488 — Compact tagged descriptors in RTL

Run `python replay488.py` with Stage 487 dependencies and Icarus on PATH. An eight-entry array stores 10-bit tags in admission order, high bit selecting flow. Search for the first tag of the selected flow, compact after removal, append an admitted tag at the new tail. Quotas and policy are synthesis parameters. No memory for operand words is included.

Check grants, issue and tag before every non-reset edge against Stage 487. Each of 16 configurations processes 16 traces with 6,144 admissions and 6,144 issues. All matched. The 98,344 clocks per configuration include resets and end at final issue per trace. Stage 490 adds the arithmetic drain.
