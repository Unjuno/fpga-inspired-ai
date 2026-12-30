"""Include beat-dependent byte routing ahead of the packed tag generator."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage303'))
from packing303 import MODES,pack,verify,build,collect


def switch(indices,limits):
    src = build('pairs',limits).replace(' = data[',' = routed[')
    assert src.count(' = routed[')==8
    lines = ['reg [63:0] routed;', 'always @* begin', 'case(addr[1:0])']
    for beat in range(4):
        lanes = indices[beat*8:beat*8+8]
        fields = ','.join(f'data[{8*(i%8)}+:8]' for i in reversed(lanes))
        lines.append(f"2'd{beat}: routed = {{{fields}}};")
    lines.extend(['endcase','end','wire [7:0] bits;'])
    return src.replace('wire [7:0] bits;', '\n'.join(lines))


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        indices,limits = pack(mode)
        verify(ROOT,mode,limits,switch(indices,limits),order=indices)
    else:
        collect(ROOT,MODES)
