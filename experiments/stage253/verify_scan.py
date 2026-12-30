"""Check serial suffix aggregation against parallel endpoint masks."""
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (206,251):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from quorum import Quorum,both
from projection import route,simulate


def expected(rows,d,factory=None):
    for row in rows:
        state = factory(row[:64]) if factory else Quorum(row[:64],f'{d}_2')
        for token in row[64:]:
            a,n,b,m = state.pair()
            yield (max(0,a)<<15)|(n<<13)|(max(0,b)<<2)|m
            state.advance(token)


def main(d,root=ROOT,shared=False,replay=None,*,factory=None,design=None,label=None):
    rows = both()[1].tolist()
    ref = list(expected(rows,d,factory))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/'ids').write_text(''.join(f'{x:x}\n' for row in rows for x in row))
        (path/'refp').write_text(''.join(f'{x:x}\n' for x in ref))
        replays = [bool(x&3) or ((x>>13)&3)>1 for x in ref] if shared else [False]*len(ref)
        if replay:
            replays = list(replay(rows,d))
        assert len(replays)==len(ref)
        (path/'redo').write_text(''.join(f'{int(x)}\n' for x in replays))
        tb = f"""module tb;
reg clk=0,start,first,load;
reg [5:0] addr;
reg [10:0] token,ids[0:{len(rows)*96-1}];
reg [25:0] refp[0:{len(ref)-1}];
reg redo[0:{len(ref)-1}];
wire done;
wire [25:0] pair;
integer i,j,k,latency;
scan dut(clk,load,start,first,addr,token,done,pair);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("redo",redo); $readmemh("ids",ids); $readmemh("refp",refp);
  for(i=0;i<{len(rows)};i=i+1) begin
    start=0; load=1;
    for(j=0;j<63;j=j+1) begin
      addr=j; token=ids[i*96+j+1]; tick;
    end
    load=0;
    for(j=0;j<32;j=j+1) begin
      first=j==0; token=ids[i*96+63+j];
      latency = redo[i*32+j] ? 127 : 64;
      for(k=0;k<latency;k=k+1) begin
        start=k==0; tick;
        if(done!==(k==latency-1)) $fatal(1,"done %d",k);
      end
      if(pair!==refp[i*32+j]) $fatal(1,"pair %d %d %h %h",i,j,pair,refp[i*32+j]);
    end
  end
end endmodule"""
        src = design or (root/('shared.v' if shared else 'scan.v')).read_text().replace('parameter D=6',f'parameter D={d}')
        simulate(path,src,tb)
        fields = [len(ref),sum(bool(x) for x in ref),sum(bool(x&3) for x in ref)]
        if shared:
            fields.append(sum(replays))
        route(path,root,label or str(d),'scan',fields)


if __name__=='__main__':
    if len(sys.argv)>1:
        main(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{d}.csv').read_text() for d in (2,3,6)]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('depth,route,cells,ram,MHz,queries,hits,pairs\n'+''.join(parts))
