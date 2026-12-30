"""Decouple service timing from the arithmetic ready path."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage492'))
from ends492 import joined, MODES
from integrated490 import main


def timed(codes,r,m):
    assert r==1
    if m in MODES:
        return joined(codes,m)
    assert m=='timer'
    src = joined(codes,'revise')
    old = 'wire service=ready && beat==0;'
    assert old in src
    return src.replace(old,"""// Four beats at four cycles each, with an always-ready result sink.
reg [3:0] remaining;
reg available;
always @(posedge clk) begin
    if(reset) begin remaining<=0; available<=1; end
    else if(issue) begin remaining<=15; available<=0; end
    else if(!available) begin
        remaining<=remaining-1;
        available<=remaining==1;
    end
end
wire service=available;""")


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,timed,[(1,m) for m in (*MODES,'timer')])
