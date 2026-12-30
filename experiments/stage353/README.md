# Stage 353 — Broadcast one weight tile to multiple streams

Use a fixed Transformer A, Stage 350 native dense integer head 116 and separate KV banks per stream. Retain PyTorch prefill, then process up to eight independent streams at a common offset. Each of the four linear maps per block keeps the Stage 347 width-96 storage layout. Load a 16, 32, 48 or 96-output portion into AVX-512 vectors and apply it across streams before advancing the input index. Separate multiply and add operations preserve reduction order. The source-level reuse factor is the number of streams. Actual cache traffic and register spills are unmeasured.

Tile −1 runs Stage 347 single-stream steps serially within one native invocation. Tile 0 visits all streams layer by layer but applies each matrix independently. Positive tiles broadcast weights. All paths use the same batched prefill and one head evaluation per stream.

For each of 1, 2, 4 and 8 streams, test four groups starting at Stage 352 windows 0, 128, 256 and 384. Feed reference tokens and compare against −1 after each prediction. Maximum absolute hidden and cache differences are zero, with no changed IDs. The first step checks the shared prefill. KV buffers start zeroed.

Run here and in subsequent CPU stages with an AVX-512F CPU, Linux and g++ 14.2 or compatible. Recorded host was a Xeon Platinum 8573C with PyTorch 2.16.0+cpu. The compiled ABI assumes the fixed dimensions, contiguous storage and validated token IDs supplied by the wrapper.

```bash
source ../stage34/env.sh
python batch353.py
```
