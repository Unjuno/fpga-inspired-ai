# Stage 368 — Grant controller safety proofs

Run `python proof368.py` with yowasp-yosys. Insert assertions as a combinational safety output in a temporary copy of each Stage 367 controller. Use two SAT time steps for each base and induction query. First require reset in the initial step. Separately assume the state invariant in that step. Prove safety after one transition in each case.

The invariant bounds occupancy, relates pointer difference to occupancy modulo 16 and constrains pending grants. Check legal widths, used count, next occupancy from both handshakes, and stability of the grant head, width and used count through stalls unless reset. All ten queries pass. This establishes safety from reset. It does not establish liveness under arbitrary backpressure, correctness of external payload storage or optimality of a grant.
