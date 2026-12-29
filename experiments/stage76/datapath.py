"""Register-to-register iCE40 cost of one narrow accumulator update."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage59'))
from route import place



def rtl(width,policy):
    flag = int(policy=='flag')
    n = width+17+flag
    full = max(width,17)+1
    if policy=='flag':
        expr = f'{{(x[{n-1}] | overflow), low}}'
    elif policy=='sat':
        expr = f"overflow ? (s[{full-1}] ? {width}'d{1<<(width-1)} : {width}'d{(1<<(width-1))-1}) : low"
    else:
        expr = 'low'
    return f"""module top(input clk, input [{n-1}:0] data, output reg [{width+flag-1}:0] result);
reg [{n-1}:0] x;
wire signed [{width-1}:0] a = x[{width-1}:0];
wire signed [16:0] t = x[{width+16}:{width}];
wire signed [{full-1}:0] s = a + t;
wire signed [{width-1}:0] low = s[{width-1}:0];
wire overflow = (s != low);
always @(posedge clk) begin
  x <= data;
  result <= {expr};
end
endmodule
"""


def verify(net,width,policy):
    rng = np.random.default_rng(76)
    sign = 1<<(width-1)
    edge = np.array([(a,b,f) for a in (-sign,-sign+1,-1,0,1,sign-2,sign-1)
                     for b in (-65536,-62992,-2,-1,0,1,2,62992,65535) for f in (0,1)])
    a,t,old = np.vstack([edge,rng.integers([-sign,-65536,0],[sign,65536,2],(8192,3))]).T
    data = (a%(2*sign)) | ((t%131072)<<width)
    result = (a+t)%(2*sign)
    if policy=='flag':
        data |= old<<(width+17)
        result |= (old|((a+t)<-sign)|((a+t)>=sign))<<width
    if policy=='sat':
        result = np.clip(a+t,-sign,sign-1)%(2*sign)
    check_cells(net,data,result)


def check_cells(net,data,result):
    latency = 2
    bits = ((data[:,None]>>np.arange(len(net['ports']['data']['bits'])))&1).T
    vals = dict(zip(net['ports']['data']['bits'],np.pad(bits.astype(int),((0,0),(0,latency)))))
    vals.update({'0':np.zeros(len(data)+latency,dtype=int),'1':np.ones(len(data)+latency,dtype=int)})
    pins = {'SB_DFFSR':'Q','SB_DFFSS':'Q','SB_DFF':'Q','SB_CARRY':'CO','SB_LUT4':'O'}
    drivers = {c['connections'][pins[c['type']]][0]:c for c in net['cells'].values() if c['type']!='$scopeinfo'}
    def bit(w):
        if w not in vals:
            c = drivers[w]
            def get(pin):
                return bit(c['connections'][pin][0])
            if c['type'] in ('SB_DFF','SB_DFFSR','SB_DFFSS'):
                assert c['connections']['C']==net['ports']['clk']['bits']
                d = get('D')
                if c['type']=='SB_DFFSR':
                    d = np.where(get('R'),0,d)
                if c['type']=='SB_DFFSS':
                    d = np.where(get('S'),1,d)
                vals[w] = np.roll(d,1)
                vals[w][0] = 0
            elif c['type']=='SB_CARRY':
                vals[w] = ((get('I0')+get('I1')+get('CI'))>=2).astype(int)
            else:
                idx = sum(get('I'+str(i))<<i for i in range(4))
                vals[w] = (int(c['parameters']['LUT_INIT'],2)>>idx)&1
        return vals[w]
    y = sum(bit(w)<<i for i,w in enumerate(net['ports']['result']['bits']))
    np.testing.assert_array_equal(y[latency:],result)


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
