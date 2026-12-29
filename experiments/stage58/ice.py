"""Map the same dot products to iCE40 with and without carry primitives."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage57'))
import sized


def check(net,q):
    x = np.random.default_rng(58).integers(-128,128,(2048,16))
    x = np.vstack((x,np.where(q<0,127,-128),np.where(q<0,-128,127),np.zeros_like(q)))
    bits = np.unpackbits(x.astype(np.uint8),axis=1,bitorder='little').T
    vals = dict(zip(net['ports']['x']['bits'],bits.astype(int)))
    vals.update({'0':0,'1':1})
    cells = net['cells'].values()
    counts = Counter(c['type'] for c in cells)
    assert set(counts)<={'SB_LUT4','SB_CARRY'}, counts
    drivers = {}
    for c in cells:
        pin = 'O' if c['type']=='SB_LUT4' else 'CO'
        drivers[c['connections'][pin][0]] = c

    def bit(w):
        if w not in vals:
            c = drivers[w]
            def get(pin):
                return bit(c['connections'][pin][0])
            if c['type']=='SB_CARRY':
                vals[w] = (get('I0')+get('I1')+get('CI'))>=2
                vals[w] = np.asarray(vals[w],dtype=int)
            else:
                idx = sum(get('I'+str(i))<<i for i in range(4))
                vals[w] = (int(c['parameters']['LUT_INIT'],2)>>idx)&1
        return vals[w]

    got = sum(bit(w)<<i for i,w in enumerate(net['ports']['y']['bits']))
    np.testing.assert_array_equal(got,(x@q)&65535)
    return counts['SB_LUT4'],counts['SB_CARRY']


def main():
    with (ROOT.parent/'stage56/raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    with tempfile.TemporaryDirectory() as tmp, (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('matrix row order sized carry luts carries'.split())
        path = Path(tmp)
        for row in rows:
            q = np.array(json.loads(row['weights']))
            jobs = []
            commands = []
            for narrow in (0,1):
                rtl = sized.rtl if narrow else sized.dot.rtl
                (path/f'{narrow}.v').write_text(rtl(q,row['order']))
                for carry in (0,1):
                    flag = '' if carry else '-nocarry'
                    commands += ['design -reset',f'read_verilog {narrow}.v',
                                 f'synth_ice40 -top top {flag} -json {len(jobs)}.json']
                    jobs.append((narrow,carry))
            (path/'map.ys').write_text('\n'.join(commands)+'\n')
            subprocess.run(['yowasp-yosys','-q','-s','map.ys'],cwd=path,check=True)
            for i,(narrow,carry) in enumerate(jobs):
                net = json.loads((path/f'{i}.json').read_text())['modules']['top']
                lut,chains = check(net,q)
                assert carry or not chains
                out.writerow([row['matrix'],row['row'],row['order'],narrow,carry,lut,chains])
            f.flush()


if __name__=='__main__':
    main()
