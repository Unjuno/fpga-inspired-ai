"""Four lanes with one sticky replay flag or independent flags."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage77'))
from feedback import simulate,place

LANES = 4


def rtl(width,policy):
    flags = {'shared':1,'individual':LANES,'wide':0}[policy]
    base = LANES*width
    full = max(width,17)+1
    lines = [f'module top(input clk, input [68:0] data, output reg [{base+flags-1}:0] result);',
             'reg [68:0] x;', 'always @(posedge clk) x <= data;', 'wire first = x[68];']
    for i in range(LANES):
        lo = i*width
        lines.extend([
            f'wire signed [{width-1}:0] a{i} = first ? 0 : result[{lo} +: {width}];',
            f'wire signed [16:0] t{i} = x[{17*i} +: 17];',
            f'wire signed [{full-1}:0] s{i} = a{i} + t{i};',
            f'wire signed [{width-1}:0] low{i} = s{i}[{width-1}:0];',
            f'wire ov{i} = s{i} != low{i};',
            f'always @(posedge clk) result[{lo} +: {width}] <= low{i};'])
    for i in range(flags):
        expr = ' | '.join(f'ov{j}' for j in range(LANES)) if flags==1 else f'ov{i}'
        lines.append(f'always @(posedge clk) result[{base+i}] <= {expr} | (~first & result[{base+i}]);')
    return '\n'.join(lines+['endmodule'])


def verify(net,width,policy):
    terms = np.random.default_rng(78).integers(-62992,62993,(512,24,LANES))
    terms[::2] //= 32
    terms[0:4] = 0
    for i in range(4):
        terms[i,3,i] = 62992
    # Python integers accommodate both the 69-bit input and up to 80 output bits.
    words = sum((terms[:,:,i].astype(object)%131072)<<(17*i) for i in range(LANES))
    words[:,::12] |= 1<<68
    actual = simulate(net,words)
    limit = 1<<(width-1)
    expected = np.zeros_like(words)
    for j in range(24):
        if j%12==0:
            s = np.zeros((len(terms),LANES),dtype=int)
            flag = np.zeros_like(s)
        s += terms[:,j]
        flag |= (s< -limit)|(s>=limit)
        expected[:,j] = sum((s[:,i].astype(object)%(2*limit))<<(i*width) for i in range(LANES))
        if policy=='individual':
            expected[:,j] |= sum(flag[:,i].astype(object)<<((LANES*width)+i) for i in range(LANES))
        if policy=='shared':
            expected[:,j] |= flag.max(1).astype(object)<<(LANES*width)
    np.testing.assert_array_equal(actual,expected)


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('width policy seed luts carries dffs cells MHz'.split())
        for width in (15,16,20):
            for policy in (('shared','individual') if width<20 else ('wide',)):
                (path/'design.v').write_text(rtl(width,policy))
                script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
                subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())['modules']['top']
                verify(net,width,policy)
                types = [c['type'] for c in net['cells'].values()]
                counts = [types.count(c) for c in ('SB_LUT4','SB_CARRY','SB_DFF')]
                for seed in (1,2,3):
                    out.writerow([width,policy,seed,*counts,*place(path,seed)])
                    f.flush()


if __name__=='__main__':
    main()
