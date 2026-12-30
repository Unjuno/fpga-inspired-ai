"""Release the lead cap after a sustained absence of ready ring heads."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage531'))
from time531 import capped
from path525 import main

MODES = ('8','32','64','16')


def design(codes,d,m):
    assert m in MODES
    src = capped(codes,d,'both')
    width = int(m).bit_length()-1
    assert 'credit[g] &&' in src and 'balance<=flow' in src
    src = src.replace('credit[g] &&','(released || credit[g]) &&')
    src = src.replace('balance<=flow','if(!released) balance<=flow')
    return src.replace('wire valid=|first;',f'''wire valid=|first;
reg [{width-1}:0] drought;
reg released;
always @(posedge clk) begin
    if(reset) begin drought<=0; released<=0; end
    else if(!released) begin
        if(valid) drought<=0;
        else if(&drought) released<=1;
        else drought<=drought+1'b1;
    end
end''')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,design,(16,),MODES,range(7,13))
