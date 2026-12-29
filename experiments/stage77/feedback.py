"""Close the accumulator feedback loop and check back-to-back dot products."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage76'))
from datapath import place


def rtl(width,policy):
    flag = int(policy=='flag')
    full = max(width,17)+1
    expr = 'low'
    if flag:
        expr = f'{{(overflow | (~first & result[{width}])),low}}'
    if policy=='sat':
        expr = f"overflow ? (s[{full-1}] ? {width}'d{1<<(width-1)} : {width}'d{(1<<(width-1))-1}) : low"
    return f"""module top(input clk, input [17:0] data, output reg [{width+flag-1}:0] result);
reg [17:0] x;
wire first = x[17];
wire signed [{width-1}:0] a = first ? 0 : result[{width-1}:0];
wire signed [16:0] t = x[16:0];
wire signed [{full-1}:0] s = a + t;
wire signed [{width-1}:0] low = s[{width-1}:0];
wire overflow = (s != low);
always @(posedge clk) begin
  x <= data;
  result <= {expr};
end
endmodule
"""


def simulate(net,words):
    # One independent stream per row. Evaluate combinational drivers from
    # the previous flip-flop outputs and update all flops simultaneously.
    flops = {}
    drivers = {}
    for c in net['cells'].values():
        pins = c['connections']
        if c['type']=='SB_DFF':
            assert pins['C']==net['ports']['clk']['bits']
            flops[pins['Q'][0]] = pins['D'][0]
        else:
            pin = {'SB_CARRY':'CO','SB_LUT4':'O'}[c['type']]
            drivers[pins[pin][0]] = c
    zeros = np.zeros(len(words),dtype=np.int64)
    state = {w:zeros for w in flops}
    outputs = []
    for word in np.pad(words,((0,0),(0,1))).T:
        vals = dict(state)
        vals.update({'0':zeros,'1':zeros+1})
        for j,w in enumerate(net['ports']['data']['bits']):
            vals[w] = ((word>>j)&1).astype(np.int64)
        def bit(w):
            if w not in vals:
                cell = drivers[w]
                def get(pin):
                    return bit(cell['connections'][pin][0])
                if cell['type']=='SB_CARRY':
                    vals[w] = ((get('I0')+get('I1')+get('CI'))>=2).astype(int)
                else:
                    idx = sum(get('I'+str(i))<<i for i in range(4))
                    vals[w] = (int(cell['parameters']['LUT_INIT'],2)>>idx)&1
            return vals[w]
        state = {w:bit(d) for w,d in flops.items()}
        outputs.append(sum(state[w].astype(object)<<j for j,w in enumerate(net['ports']['result']['bits'])))
    return np.stack(outputs[1:],axis=1)


def verify(net,width,policy):
    terms = np.random.default_rng(77).integers(-62992,62993,(2048,24))
    terms[:3,:12] = np.array([62992,-62992,0])[:,None]
    terms[:3,12:] = 0
    words = terms%131072
    words[:,::12] |= 1<<17
    actual = simulate(net,words)
    expected = np.empty_like(actual)
    sign = 1<<(width-1)
    for j,term in enumerate(terms.T):
        if j%12==0:
            s = np.zeros(len(terms),dtype=int)
            flag = np.zeros(len(terms),dtype=int)
        s += term
        flag |= (s< -sign)|(s>=sign)
        if policy=='sat':
            s = s.clip(-sign,sign-1)
        expected[:,j] = s%(2*sign)
        if policy=='flag':
            expected[:,j] |= flag<<width
    np.testing.assert_array_equal(actual,expected)


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('width policy seed luts carries dffs cells MHz'.split())
        for width in (15,16,17,20,21):
            for policy in (('wrap','flag','sat') if width<20 else ('wrap',)):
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
