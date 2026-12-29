# Stage 51 — FFN width and calibration sweep

Run `source ../stage34/env.sh && python sweep.py && python summarize.py`
in the Stage 49 environment. Same eight-channel static selection and ridge
.001 correction as Stage 50. Vary calibration prefix length within the first
two training batches of seeds 34101–34104. One frozen model and three shared
evaluation domains. All 96 compact networks and 288 split scores retained.

| Calibration tokens | Width 16 | 32 | 48 | 64 | 80 | 96 | 128 | 144 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|96|.074215|.009618|.009920|.007886|.004862|.007142|.001819|.001309|
|384|.081603|.004221|.004043|.004159|.005428|.001121|.000854|.000471|
|2304|.051443|.002828|.001746|.001752|.001680|.000835|.000359|.000364|

Cells show worst absolute mean NLL change from dense across four calibration
seeds and three text domains. Width 32 leaves 307872 parameters versus
446112 dense. At 2304 tokens, width 16 degrades on every domain on average,
and width 32 has smaller deviations. This grid does not locate a universal
minimum width. Repeated domains, overlapping calibration prefixes and
one checkpoint. Average NLL can mask changed predictions.
