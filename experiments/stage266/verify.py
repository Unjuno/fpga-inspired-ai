"""Replay full projection streams against the independent temporal bound."""
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (206,264):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from certify import T,trial,both,read,packed,unique,tables
from projection import simulate,route


@T.no_grad()
def main(shift):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(117,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    rows = both()[1][::64]
    v,z = next(tables(rows,model,q,s,index,codes,inv))
    keys = z.long()*2048-T.arange(2048)
    top = keys.topk(5).values
    refs = []
    for r in range(len(rows)):
        anchor = 0
        for t in range(95):
            delta = v[r,t]-((v[r,anchor]>>shift)<<shift)
            bound = int(delta.amax(-1).sum())
            cutoff = int(top[r,anchor,4]//2048)
            ids = (-top[r,anchor,:4])%2048
            best = int(keys[r,t,ids].max()//2048)
            accept = t>0 and best>cutoff+bound
            refs.append((best,cutoff,bound,int(accept)))
            if not accept:
                anchor = t
            else:
                assert keys[r,t,ids].max()==top[r,t,0]
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name,seq,bits in [('values',v.flatten().tolist(),16),*zip(
                ('best','cutoff','total','accept'),zip(*refs),(21,21,22,1))]:
            (path/name).write_text(''.join(f'{x&((1<<bits)-1):x}\n' for x in seq))
        tb = f"""module tb;
reg clk=0,valid,first;
reg [8:0] addr;
reg [15:0] x,stream[0:{v.numel()-1}];
reg [20:0] best[0:{len(refs)-1}],cutoff[0:{len(refs)-1}];
reg [21:0] sums[0:{len(refs)-1}];
reg flag[0:{len(refs)-1}];
wire done,accept;
wire [21:0] total;
integer i,j;
bound dut(clk,valid,first,addr,x,best[i],cutoff[i],done,accept,total);
initial begin
  $readmemh("values",stream); $readmemh("best",best); $readmemh("cutoff",cutoff);
  $readmemh("total",sums); $readmemh("accept",flag);
  for(i=0;i<{len(refs)};i=i+1) begin
    first=i%95==0;
    for(j=0;j<386;j=j+1) begin
      valid=j<384; addr=j; x=valid ? stream[i*384+j] : 0;
      #1 clk=1; #1 clk=0;
      if((i>0 || j>1) && done!==(j==385)) $fatal(1,"done %d %d",i,j);
    end
    if(accept!==flag[i] || (!first && total!==sums[i])) $fatal(1,"result %d %h %h",i,total,sums[i]);
  end
end endmodule"""
        src = (ROOT/'bound.v').read_text().replace('parameter S=0',f'parameter S={shift}')
        simulate(path,src,tb)
        route(path,ROOT,str(shift),'bound',[len(refs),sum(x[-1] for x in refs)])


if __name__=='__main__':
    if len(sys.argv)>1:
        main(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (0,4,8)]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('shift,route,cells,ram,MHz,tokens,skips\n'+''.join(parts))
