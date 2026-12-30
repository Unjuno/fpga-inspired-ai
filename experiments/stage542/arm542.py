"""Enable the watchdog after the first reply or first compute pop."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage536'))
from watch536 import main, design as original

MODES = ('response8','pop8','response16','pop16')


def design(codes,d,m):
    assert m in MODES
    signal = 'response' if m.startswith('response') else 'pop'
    src = original(codes,d,m[len(signal):])
    assert 'wire pop=valid && ready;' in src
    src = src.replace('reg released;', 'reg released,armed;')
    src = src.replace('else if(!released) begin','else if(armed && !released) begin')
    return src.replace('wire pop=valid && ready;',f'''wire pop=valid && ready;
always @(posedge clk) begin
    if(reset) armed<=0;
    else if({signal}) armed<=1;
end''')


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,design,(16,),MODES,range(7,13))
