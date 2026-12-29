# Stage 93 — fractional precision and zeroed attention weights

Run `source ../stage34/env.sh && python fixed_exp.py` in Stage 92's
environment. Use 23/16 and six fractional address bits. Round the 64
mantissas to integers scaled by 2^b. Right shift by the integer exponent,
either truncating or adding half a unit before shifting. Zero exponent
uses no offset. Row maxima retain weight 2^b, so denominators stay
positive. Sum in int32 and divide in FP32. b denotes fractional bits,
so 1.0 requires b+1 unsigned bits.

| b | Floor zero % | Nearest zero % | Worst KL floor | Worst KL nearest |
|---:|---:|---:|---:|---:|
|4|77.39|68.30|.005548|.000996|
|6|58.76|49.70|.000805|.0000944|
|8|41.84|35.52|.0000839|.00000713|
|10|30.41|26.29|.00000766|.00000154|
|12|22.82|19.94|.000000756|.00000112|
|16|13.20|11.38|.000000994|.00000106|

counts.csv pools 23195136 valid causal scores per setting. Floor creates
more zeros at every precision. Nearest has lower worst KL through ten
fractional bits but higher at twelve and sixteen. Small differences near
the Stage 92 coefficient error are not evidence of broad superiority.
Dense arithmetic is still executed. Stage 95 evaluates scheduling effects.
