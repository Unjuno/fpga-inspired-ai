"""Route grouped thresholds with physical lane reordering or inverse threshold mapping."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for n in (294,295):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from cluster import layout,POLICIES
from narrow import collect
from thresholds import verify,design,pack

MODES = list(POLICIES)+['fixed_'+p for p in POLICIES if p not in ('identity','native8','sorted1')]


def build(mode):
    policy = mode.removeprefix('fixed_')
    order,levels = layout(policy)
    if mode.startswith('fixed_'):
        levels = levels[order.argsort()]
    levels = levels.tolist()
    src = design(levels)
    if levels==levels[:8]*4:
        # No address-dependent selection when the four beats have the same lane constants.
        start = src.index('reg [63:0] limit;')
        end = src.index('wire [7:0] bits;',start)
        src = src[:start]+f"wire [63:0] limit = 64'h{pack(levels[:8]):016x};\n"+src[end:]
    return levels,src


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        verify(ROOT,mode,*build(mode))
    else:
        collect(ROOT,MODES)
