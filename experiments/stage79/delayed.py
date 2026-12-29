"""Move the four-lane sticky reduction one cycle later."""
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage78'))
import tile


def rtl(width):
    base = width*4
    source = tile.rtl(width,'shared')
    lines = source.splitlines()
    assert lines[-2].startswith(f'always @(posedge clk) result[{base}]')
    return '\n'.join(lines[:-2])+f"""
reg [3:0] overflow_q;
reg first_q;
always @(posedge clk) begin
  overflow_q <= {{ov3,ov2,ov1,ov0}};
  first_q <= first;
  result[{base}] <= (|overflow_q) | (~first_q & result[{base}]);
end
endmodule
"""


def verify(net,width):
    rng = np.random.default_rng(79)
    t = rng.integers(-62992,62993,(1024,24,4))
    t[::2] //= 32
    t[:8] = 0
    for i in range(8):
        t[i,11 if i<4 else 12,i%4] = 62992
    words = sum((t[:,:,i].astype(object)%131072)<<(17*i) for i in range(4))
    words[:,::12] |= 1<<68
    actual = tile.simulate(net,np.pad(words,((0,0),(0,1))))
    sums = t.reshape(-1,2,12,4).cumsum(2)
    limit = 1<<(width-1)
    flags = np.maximum.accumulate(((sums< -limit)|(sums>=limit)).any(3),axis=2)
    np.testing.assert_array_equal(actual[:,1:]>>(4*width),flags.reshape(-1,24))
    for i in range(4):
        np.testing.assert_array_equal((actual[:,:24]>>(i*width))%(2*limit),
                                      sums[:,:,:,i].reshape(-1,24)%(2*limit))


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('width policy seed luts carries dffs cells MHz'.split())
        for width in (15,16):
            (path/'design.v').write_text(rtl(width))
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            net = json.loads((path/'net.json').read_text())['modules']['top']
            verify(net,width)
            types = [c['type'] for c in net['cells'].values()]
            counts = [types.count(c) for c in ('SB_LUT4','SB_CARRY','SB_DFF')]
            for seed in (1,2,3):
                out.writerow([width,'delayed',seed,*counts,*tile.place(path,seed)])
                f.flush()


if __name__=='__main__':
    main()
