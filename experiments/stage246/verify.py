"""Verify every prompt and reference suffix lookup including both counts."""
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (206,245):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from mapping import Mapped,both
from projection import simulate,route


def expected(rows,mode):
    for row in rows:
        table = Mapped([],mode)
        for j,token in enumerate(row[1:],1):
            if j<64:
                table.push(token)
            else:
                table.hist.append(token)
            a,n,b,m = table.pair()
            yield 0 if a<0 else (1<<26)|(a<<15)|(n<<13)|(max(0,b)<<2)|m


def main(mode,root=ROOT,serial=False):
    clear = (1<<(6 if mode=="add" else int(mode))) if serial else 0
    rows = both()[1].tolist()
    ref = list(expected(rows,mode))
    size = len(ref)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/'ids').write_text(''.join(f'{x:x}\n' for row in rows for x in row[1:]))
        (path/'refp').write_text(''.join(f'{x:x}\n' for x in ref))
        tb = f"""module tb;
reg clk=0,start,first,allow_write;
reg [10:0] token,ids[0:{size-1}];
reg [26:0] refp[0:{size-1}];
wire hit;
wire [25:0] pair;
integer i;
direct dut(clk,start,first,allow_write,token,hit,pair);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("ids",ids); $readmemh("refp",refp);
  for(i=0;i<{size};i=i+1) begin
    first=i%95==0; allow_write=i%95<63; token=ids[i];
    start=1; tick; start=0; if(first) repeat({clear}) tick; tick;
    if(hit!==refp[i][26] || (hit && pair!==refp[i][25:0])) $fatal(1,"mismatch %d",i);
  end
end endmodule"""
        src = (ROOT/'direct.v').read_text().replace('B=6, FOLD=1',
                'B=6, FOLD=0' if mode=='add' else f'B={mode}, FOLD=1')
        if serial:
            src = src.replace('SERIAL=0','SERIAL=1')
        simulate(path,src,tb)
        route(path,root,mode,'direct',[size,sum(bool(x) for x in ref)])


if __name__=='__main__':
    if len(sys.argv)>1:
        main(sys.argv[1])
    else:
        parts = [(ROOT/f'rows_{m}.csv').read_text() for m in ('add','5','6','7','8')]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,queries,hits\n'+''.join(parts))
