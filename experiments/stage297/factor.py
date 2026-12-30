"""Factor the exact four-beat signed threshold function around LUT4 inputs."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage292'))
from thresholds import verify,design

MODES = ('mux4','mux2','constant','serial','pairs')


def truth(name,inputs,values):
    size = len(values)
    bits = sum(int(v)<<i for i,v in enumerate(values))
    return [f"wire [{size-1}:0] {name}_table = {size}'h{bits:x};",
            f"wire {name} = {name}_table[{{{inputs}}}];"]


def build(mode,levels):
    src = design(levels)
    if mode=='mux4':
        return src
    if mode=='mux2':
        return src.replace('case(addr)','case(addr[1:0])')
    lines = ['wire [7:0] bits;']
    for lane in range(8):
        limits = [x+128 for x in levels[lane::8]]
        x = f'x{lane}'
        lines.append(f"wire [7:0] {x} = data[{lane*8}+:8] ^ 8'h80;")
        if mode=='constant':
            lines.append(f'wire [3:0] cmp{lane};')
            for j,c in enumerate(limits):
                lines.append(f"assign cmp{lane}[{j}] = {x}>=8'd{c};")
            lines.append(f'assign bits[{lane}] = cmp{lane}[addr[1:0]];')
            continue
        carry = "1'b1"
        if mode=='serial':
            for i in range(8):
                name = f'c{lane}_{i}'
                # Index is {beat,current bit,lower comparison}.
                result = [int(v>=(2*((cut>>i)&1)+1)) for cut in limits for v in range(4)]
                lines.extend(truth(name,f'addr[1:0],{x}[{i}],{carry}',result))
                carry = name
        else:
            for i in range(0,8,2):
                name = f'p{lane}_{i}'
                fields = f'addr[1:0],{x}[{i}+:2]'
                vals = [(v,(c>>i)&3) for c in limits for v in range(4)]
                lines.extend(truth(name+'gt',fields,[v>c for v,c in vals]))
                lines.extend(truth(name+'eq',fields,[v==c for v,c in vals]))
                lines.append(f'wire {name} = {name}gt | ({name}eq & {carry});')
                carry = name
        lines.append(f'assign bits[{lane}] = {carry};')
    return src[:src.index('reg [63:0] limit;')]+'\n'.join(lines)+'\n'+src[src.index('nearest selector'):]


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        with (ROOT.parent/'stage291/medians.csv').open() as f:
            limits = [int(r['threshold']) for r in csv.DictReader(f)][::3]
        verify(ROOT,mode,limits,build(mode,limits))
    else:
        parts = [(ROOT/f'rows_{m}.csv').read_text() for m in MODES]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,beats,queries,cycles\n'+''.join(parts))
