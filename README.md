# FPGA-inspired AI

Experimental research on transferring FPGA and EDA design principles into AI, machine learning and autoregressive language models. The objective is not merely deploying neural networks on FPGAs: it is redesigning computation graphs, training and inference using resource sharing, logic rewriting, technology mapping, partial reconfiguration and streaming dataflow.

**Status:** exploratory research, not a validated large-scale LLM architecture. Negative results are retained. No FPGA hardware or GPU speedup claims are made.

## Research record

| Stage | Focus |
|---|---|
| 01 | 36 independent FPGA/EDA principles: CPU micro-experiments |
| 02 | Automatic LUT input partition and identifiability |
| 03 | Joint operator and wiring selection, logical certificates |
| 04 | Incremental circuits, GF(2) learning and Boolean factoring |
| 05 | Reed–Muller-inspired noise-tolerant learning |
| 06 | Fixed-point arithmetic, bit-serial inference and real-valued targets |
| 07 | Technology mapping in a small decoder-only Transformer |
| 08 | Shared latent KV, algebraic rewriting and bounded attention pruning |
| 09 | Local fine-tuning and replaceable Transformer blocks |
| 10 | Token-wise routing, resource sharing and packed execution |
| 11 | Certified top-k pruning and partial dot products |
| 12 | Streaming attention, KV buffers and cross-entropy |
| 13 | Jointly optimized Transformer and architecture reuse |
| 14 | Cross-scale transfer, scratch training versus conversion |
| 15 | Progressive reconfiguration during training (next experiment) |

## Findings and limitations

- Circuit-inspired decomposition can generalize when the target's inductive bias matches; it fails on unstructured functions and some noisy targets.
- Shared latent KV and low-rank affine FFNs can reduce cache and inference cost. These overlap existing research (MLA, model compression and hardware-aware architecture search).
- Dynamic routing, LUT activations and bit-serial pruning did not beat dense optimized CPU execution in the measured settings.
- The same-parameter narrow Transformer is a particularly important baseline: stage 14 did not establish a quality advantage over it.
- All timings are backend-specific exploratory CPU measurements. Models trained on small technical-text corpora do not establish large-LLM capabilities. Distinguish logical tensor bytes/MACs from physical memory and elapsed time.
- Prior results are archived with their original protocols; no claim of independent full reproduction is made by this import.

## Publication status

The initial commit is a research index. Original experiments are stored in 14 separate archives; the GitHub text connector cannot directly upload the local binary archives or checkpoints. Text exports and available code will be added separately, with provenance and transfer limitations stated explicitly. Do not interpret an absent file as a completed experiment or a missing result as zero.

## References

- [Differentiable Logic Gate Networks](https://arxiv.org/abs/2210.08277)
- [Logic synthesis meets machine learning](https://arxiv.org/abs/2012.02530)
- [HAT](https://arxiv.org/abs/2005.14187)
- [DeepSeek-V2 (MLA)](https://arxiv.org/abs/2405.04434)
- [FlashAttention](https://arxiv.org/abs/2205.14135)
- [Cut Cross-Entropy](https://arxiv.org/abs/2411.09009)
- [LoRA](https://arxiv.org/abs/2106.09685)

Licensing: no new license has been assigned by this import. Respect upstream licenses for third-party data and software.
