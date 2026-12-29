# Stage 64 — FP16 scale control at equal payload

Run `source ../stage34/env.sh && python half.py` under Stage 61 conditions
on a little-endian host. Use the same max-based quantizer but store the
scale as FP16 before quantizing or use a signed eight-bit exponent.
For every condition, pack and unpack 128 synthetic vectors including a
zero vector. Verify byte counts and exact decoded values. Header comes
first per group, then signed two's-complement codes in low-bit-first order.
Network evaluation simulates the quantizer in FP32 without byte transfers.

| Bits | Pow2 group | FP16 group | Max KL pow2 | Max KL FP16 |
|---:|---:|---:|---:|---:|
|4|4|8|.00020889|.00039880|
|4|8|16|.00096860|.00095006|
|4|16|32|.0023885|.0029648|
|4|32|64|.0067118|.0062580|
|6|4|8|.000012989|.000010764|
|6|8|16|.000021267|.000018151|
|6|16|32|.000035001|.000034445|
|6|32|64|.000085005|.000058177|
|8|4|8|.000000818|.000000796|
|8|8|16|.000001778|.000001149|
|8|16|32|.000002884|.000001947|
|8|32|64|.000005246|.000003135|

At equal packed bits per value, FP16 has lower worst-domain KL in 10/12
pairs, reversing most of Stage 61's advantage against FP32 metadata.
That result depends on the chosen storage baseline. These numbers exclude
alignment padding and do not quantify decompression logic or energy.
