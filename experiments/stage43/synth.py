"""Map Transformer constant multiplier banks to generic 4-LUTs."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage38'))
import digits


def rtl(weights, mode):
    lines = ['module top(input [7:0] x, output [255:0] y);',
             'wire [15:0] z = {8\'b0,x};']
    for i,w in enumerate(weights):
        if mode == 'mul':
            expr = f"z * 16'd{abs(w)}"
        else:
            expr = "16'd0"
            for term in digits.recode(abs(w), mode=='csd'):
                op = '+' if term>0 else '-'
                expr += f' {op} (z << {abs(term).bit_length()-1})'
        sign = '-' if w<0 else ''
        lines.append(f'assign y[{16*i} +: 16] = {sign}({expr});')
    return '\n'.join(lines+['endmodule'])


def check(net,weights):
    # Simulate the mapped graph for every possible input.
    nodes = {}
    for cell in net['cells'].values():
        assert cell['type']=='$lut'
        ports = cell['connections']
        nodes[ports['Y'][0]] = (ports['A'],int(cell['parameters']['LUT'],2))
    for x in range(256):
        values = {'0':0,'1':1}
        values.update({b:(x>>i)&1 for i,b in enumerate(net['ports']['x']['bits'])})
        def bit(b):
            if b not in values:
                args,lut = nodes[b]
                index = sum(bit(a)<<j for j,a in enumerate(args))
                values[b] = (lut>>index)&1
            return values[b]
        got = sum(bit(b)<<j for j,b in enumerate(net['ports']['y']['bits']))
        assert got == sum(((x*w)&65535)<<(16*j) for j,w in enumerate(weights))
    return len(nodes)


def main():
    m = digits.trial.make('A',34101,'eager')
    mapping,_ = digits.table(8,True,0)
    jobs = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        script = []
        for name,p in m.named_parameters():
            if not name.startswith('blocks.0.') or p.ndim!=2:
                continue
            q = digits.quant(p.detach(),8,mapping)[0]
            for col in (0,1,2):
                weights = q[:16,col].tolist()
                for mode in ('mul','binary','csd'):
                    i = len(jobs)
                    jobs.append((name,col,mode,weights))
                    (path/f'{i}.v').write_text(rtl(weights,mode))
                    script += ['design -reset',f'read_verilog {i}.v',
                               'synth -top top -noabc','abc -lut 4','clean',f'write_json {i}.json']
        (path/'map.ys').write_text('\n'.join(script)+'\n')
        subprocess.run(['yowasp-yosys','-q','-s','map.ys'],cwd=path,check=True)
        with (ROOT/'raw.csv').open('w') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow('matrix column mode weights lut4'.split())
            for i,job in enumerate(jobs):
                net = json.loads((path/f'{i}.json').read_text())['modules']['top']
                writer.writerow([*job,check(net,job[-1])])


if __name__=='__main__':
    main()
