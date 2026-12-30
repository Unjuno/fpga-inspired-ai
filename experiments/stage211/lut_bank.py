"""Route a narrower coefficient ROM and shared decode table in the combined head."""
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (207,210):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from joint import build,verify,route
from codes import compress


def encode(qa,policy):
    restored,lut,codes = compress(qa,policy)
    bits = int(policy[-1])

    def decode(path,src):
        (path/'coeff.hex').write_text(''.join(f'{v:x}\n' for v in codes.flatten().tolist()))
        cases = '\n'.join(f"{i}: weight = 8'h{v&255:x};" for i,v in enumerate(lut.tolist()))
        assert 'reg signed [7:0] coeff' in src and 'weight <= coeff' in src
        src = src.replace('reg signed [7:0] coeff',f'reg [{bits-1}:0] coeff')
        src = src.replace('weight <= coeff','code_q <= coeff')
        lane,src = src.split('module top(')
        assert src.count('reg signed [7:0] weight;')==1
        return lane+'module top('+src.replace('reg signed [7:0] weight;',f'''reg signed [7:0] weight;
reg [{bits-1}:0] code_q;
always @* case(code_q)
{cases}
default: weight = 0;
endcase''')
    return restored,decode


def main(method,policy):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        src,cycles,changed = build(path,method,encoder=lambda qa:encode(qa,policy))
        verify(path,src,len(cycles))
        fields = [policy,len(cycles),int(cycles[:24].sum()),int(cycles[24:48].sum()),int(cycles[48]),changed]
        route(path,ROOT,method+'_'+policy,'top',fields)


if __name__=='__main__':
    main(*sys.argv[1:])
