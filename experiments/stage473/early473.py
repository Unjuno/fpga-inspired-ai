"""Exploit zero-preserving per-field codes to move gating off the decode path."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import csv
import json
import subprocess
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage472'))
from decode472 import (T, Decoder, corpus, build, operands, frozen, fields, vectors,
                       simulate, TB, registered, source, measure, HEADER)


def early(codes,mode):
    assert all(c[0]==0 and np.count_nonzero(c)==len(c)-1 for c in codes)
    src = source(codes,3)
    if mode=='dense':
        return src.replace('EN=3','EN=0')
    assert mode in ('bus','ahead')
    src = src.replace('input signed [7:0] x','input [3:0] mask,input signed [7:0] x')
    src = src.replace('(!(EN & 1) || x!=0) && (!(EN & 2) || w!=0)','mask[i]')
    data = 'bus' if mode=='bus' else 'x'
    logic = f"""wire [3:0] live;
genvar j;
generate for(j=0;j<4;j=j+1) begin: detect
    assign live[j]=(|{data}[7:0]) && (|{data}[8+6*j +: 6]);
end endgenerate
"""
    if mode=='ahead':
        logic += """reg [3:0] mask;
always @(posedge clk) begin
    if(reset) mask<=0;
    else if(a[2]) mask<=live;
end
"""
    else:
        logic += 'wire [3:0] mask=live;\n'
    return src.replace('dot mac(',logic+'dot mac(').replace('b[0],dec','b[0],mask,dec')


def evaluate(path,pool,out,head,data,order,variants,seeds):
    for name,src,latency in variants:
        cycles,sums = vectors(path,fields(data,order),True,latency)
        assert np.array_equal(sums.reshape(data[2].shape),data[2])
        simulate(path,src,TB.replace('CYCLES',str(cycles)))
        subprocess.run(['yowasp-yosys','-q','-p',
                        'read_verilog design.v; synth_ice40 -top head -json net.json'],
                       cwd=path,check=True)
        net = json.loads((path/'net.json').read_text())
        for row in pool.map(measure,[(net,p,name) for p in seeds]):
            out.writerow([head,*row,latency])


def experiment(path,root,variants,seeds):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (root/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER+['latency'])
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            evaluate(path,pool,out,head,operands(dec,test,1,32),order,variants(codes),seeds)
            f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,T.inference_mode():
        experiment(Path(tmp),ROOT,lambda c: [(m,early(c,m),5) for m in ('dense','bus','ahead')],(4,5,6))
