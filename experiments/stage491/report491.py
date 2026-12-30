"""Compare the standalone queue and the integrated internal timing."""
from pathlib import Path
from statistics import median
import csv

ROOT = Path(__file__).resolve().parent.parent
for stage in (489,491):
    with (ROOT/f'stage{stage}/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for key in dict.fromkeys((r['reserve'],r['mode']) for r in rows):
        group = [r for r in rows if (r['reserve'],r['mode'])==key]
        print(stage,*key,*(round(median(float(r[k]) for r in group),2)
                           for k in ('cells','regs','mhz','wires')))
