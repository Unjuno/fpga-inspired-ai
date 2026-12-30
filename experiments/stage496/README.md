# Stage 496 — Reset and contention stress for registered scheduling

Run `python stress496.py`. Simulate compact round robin, revise and timer side by side for 12,000 cycles per frozen head. Offer independent requests in phases with probabilities 0.01, 0.2, 0.04 and 0.8. Hold requests until granted. Use a deterministic operand function of the common address and check the three addresses before every non-reset edge. Compare grants and issues, check timer availability against actual service, then compare valid, tag and accumulator outputs after every edge.

The three designs matched over 36,000 cycles including 186 reset edges and 1,098 simultaneous full-queue exchanges. There were 1,828 issues and 1,654 completions. Resets intentionally flush queued and in-flight work and the test stops without draining. This checks agreement under the fixed timing contract. Independent arithmetic checks are in Stage 494.
