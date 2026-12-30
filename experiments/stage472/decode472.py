"""Test one extra decode register against a frozen three-bit split."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import sys
import json
import subprocess
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage471'))
from verify471 import (T, Decoder, build, corpus, operands, frozen, fields, vectors,
                       source, simulate, TB)
from pipeline470 import measure, HEADER


def registered(codes):
    src = source(codes,3)
    old = 'dot mac(clk,reset,b[2],b[1],b[0],dec[7:0],dec[31:8],result,sums);'
    assert old in src
    return src.replace(old,"""reg [31:0] decoded;
reg [2:0] ctrl;
always @(posedge clk) begin
    if(reset) begin ctrl<=0; decoded<=0; end
    else begin
        ctrl<=b;
        if(b[2]) decoded<=dec;
    end
end
dot mac(clk,reset,ctrl[2],ctrl[1],ctrl[0],decoded[7:0],decoded[31:8],result,sums);""")


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER+['latency'])
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            data = operands(dec,test,1,32)
            for name,src,latency in [('split3',source(codes,3),5),('decoded',registered(codes),6)]:
                cycles,sums = vectors(path,fields(data,order),True,latency)
                assert np.array_equal(sums.reshape(data[2].shape),data[2])
                simulate(path,src,TB.replace('CYCLES',str(cycles)))
                subprocess.run(['yowasp-yosys','-q','-p',
                                'read_verilog design.v; synth_ice40 -top head -json net.json'],
                               cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())
                for row in pool.map(measure,[(net,p,name) for p in (4,5,6)]):
                    out.writerow([head,*row,latency])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
