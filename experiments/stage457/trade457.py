"""Replay final link schedules in the Stage 447 MAC activity model."""
import csv
from pathlib import Path
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (447,456):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from alternate456 import T, Decoder, build, corpus, operands, fields, WIDTHS, table, changes, encoded
from order447 import transitions


@T.inference_mode()
def main(api):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT.parent/'stage456/raw.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['train']==r['next_cost'] or r['step']=='0']
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed block start mode phase gating input_bits link_bits mac_bits total'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            calibration = operands(dec,train,4)
            tests = {b:operands(dec,test,b) for b in (0,2)}
            for row in rows:
                if int(row['seed'])!=seed:
                    continue
                order = np.array(list(row['schedule']),dtype=int).reshape(24,4)
                phase = 'initial' if row['step']=='0' else 'final'
                for block,data in tests.items():
                    link = int(row[f'block{block}'])
                    raw = changes(encoded(data,order,[np.arange(1<<w) for w in WIDTHS]))
                    codes = [table(w,row['mode'],x) for w,x in zip(WIDTHS,fields(calibration,order))]
                    assert changes(encoded(data,order,codes))==link
                    for gating in ('dense','both'):
                        mac = int(transitions(*data[:2],order,gating=='both').sum())
                        out.writerow([seed,block,row['start'],row['mode'],phase,gating,
                                      raw,link,mac,raw+link+mac])


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(build(tmp))
