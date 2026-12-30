"""Restore the three-word limit after sustained head availability."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage536'))
from watch536 import main, design as original

MODES = ('wide16','wide64','tight16','tight64')


def design(codes,d,m):
    assert m in MODES
    width = int(m.lstrip('abcdefghijklmnopqrstuvwxyz')).bit_length()-1
    bound = 7 if m.startswith('tight') else 128
    bits = (2*bound).bit_length()
    src = original(codes,d,'16')
    i = src.index('reg [2:0] balance;')
    j = src.index('wire selected=',i)
    src = src[:i]+f'''reg [{bits-1}:0] balance;
wire [1:0] credit={{balance>{bound-3},balance<{bound+3}}};
wire [1:0] loose={{balance!=0,balance!={2*bound}}};
'''+src[j:]
    src = src.replace('balance<=3;',f'balance<={bound};')
    src = src.replace('if(!released) balance<=flow','balance<=flow')
    src = src.replace('(released || credit[g])','((locked && saved==g) || (released ? loose[g] : credit[g]))')
    i = src.index('reg [3:0] drought;')
    j = src.index('wire ready;',i)
    return src[:i]+f'''reg [{width-1}:0] streak;
reg released;
always @(posedge clk) begin
    if(reset) begin streak<=0; released<=0; end
    else if(valid!=released) streak<=0;
    else if(released ? (&streak) : (&streak[3:0])) begin
        released<=!released;
        streak<=0;
    end else streak<=streak+1'b1;
end
'''+src[j:]


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,design,(16,),MODES,range(7,13))
