"""Synthesize complete small dot products and simulate mapped truth tables."""
from pathlib import Path
import sys
import subprocess
import tempfile
import json
import csv
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage55'))
from accum import compress, digits, trial


def rtl(q,order):
    lines = ['module top(input [127:0] x, output [15:0] y);']
    wires = []
    for i,w in enumerate(q):
        lines.append(f'wire signed [7:0] x{i} = x[{i*8} +: 8];')
        lines.append(f"wire signed [15:0] v{i} = x{i} * ({w});")
        wires.append(f'v{i}')
    if order=='magnitude':
        wires = [wires[i] for i in np.argsort(abs(q))]
    for level in range(4):
        new = []
        for i in range(0,len(wires),2):
            name = f's{level}_{i}'
            lines.append(f'wire signed [15:0] {name} = {wires[i]} + {wires[i+1]};')
            new.append(name)
        wires = new
    return '\n'.join(lines+[f'assign y = {wires[0]};','endmodule'])


def check(net,q):
    x = np.random.default_rng(56).integers(-128,128,(1024,16))
    x = np.vstack((x,np.where(q<0,127,-128),np.where(q<0,-128,127),np.zeros_like(q)))
    bits = np.unpackbits(x.astype(np.uint8),axis=1,bitorder='little').T
    vals = dict(zip(net['ports']['x']['bits'],bits.astype(int)))
    vals.update({'0':0,'1':1})
    depths = {k:0 for k in vals}
    graph = {}
    for cell in net['cells'].values():
        assert cell['type']=='$lut'
        graph[cell['connections']['Y'][0]] = (cell['connections']['A'],int(cell['parameters']['LUT'],2))
    def evaluate(w):
        if w not in vals:
            args,lut = graph[w]
            idx = sum(evaluate(a)<<i for i,a in enumerate(args))
            vals[w] = (lut>>idx)&1
            depths[w] = 1+max(depths[a] for a in args)
        return vals[w]
    y = net['ports']['y']['bits']
    got = sum(evaluate(w)<<i for i,w in enumerate(y))
    np.testing.assert_array_equal(got,(x@q)&65535)
    return len(graph),max(depths[w] for w in y)


def main():
    m = compress(trial.make('A',34101,'eager').eval(),32)
    mapping,_ = digits.table(4,True,0)
    jobs = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        commands = []
        for name,p in m.named_parameters():
            if '.ff.' not in name or p.ndim!=2:
                continue
            q = digits.quant(p.detach(),4,mapping)[0].numpy()
            for row in (0,1):
                for order in ('original','magnitude'):
                    i = len(jobs)
                    jobs.append((name,row,order,q[row,:16]))
                    (path/f'{i}.v').write_text(rtl(q[row,:16],order))
                    commands += ['design -reset',f'read_verilog {i}.v',
                                 'synth -top top -noabc','abc -lut 4','clean',f'write_json {i}.json']
        (path/'map.ys').write_text('\n'.join(commands)+'\n')
        subprocess.run(['yowasp-yosys','-q','-s','map.ys'],cwd=path,check=True)
        with (ROOT/'raw.csv').open('w') as f:
            out = csv.writer(f,lineterminator='\n')
            out.writerow('matrix row order weights luts levels'.split())
            for i,(name,row,order,q) in enumerate(jobs):
                net = json.loads((path/f'{i}.json').read_text())['modules']['top']
                out.writerow([name,row,order,q.tolist(),*check(net,q)])


if __name__=='__main__':
    main()
