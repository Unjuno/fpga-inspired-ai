"""Run the Stage 120 RTL against Stage 121 model-derived streams."""
from pathlib import Path
import csv
import sys
import tempfile
import subprocess
ROOT = Path(__file__).resolve().parent
for stage in (120,121):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from selector import rtl
from keys import T,setup,quant,encode


def verify(path,bits,pipe,score,p):
    n = bits+12
    mask = (1<<bits)-1
    streams = score[:,p].reshape(-1,128,16).transpose(1,2).reshape(-1,128)
    ids = p.view(128,16).T.repeat(len(score),1)
    packed = ((streams&mask)<<11)|ids
    keys = ((streams+(1<<(bits-1)))<<11)|(2047-ids)|(1<<(n-1))
    expected = keys.topk(2).values.tolist()
    (path/'data.hex').write_text(''.join(f'{x:x}\n' for x in packed.flatten().tolist()))
    (path/'expected.hex').write_text(''.join(f'{a+(b<<n):x}\n' for a,b in expected))
    (path/'design.v').write_text(rtl(bits,2,pipe))
    (path/'tb.v').write_text(f"""module tb;
reg clk=0,reset=0,valid=0;
reg [{bits+10}:0] data [0:{packed.numel()-1}],x;
reg [{2*n-1}:0] expected [0:{len(expected)-1}];
wire [{2*n-1}:0] result;
top dut(clk,reset,valid,x[{bits+10}:11],x[10:0],result);
integer i,j;
initial begin
  $readmemh("data.hex",data);
  $readmemh("expected.hex",expected);
  for (i=0;i<{len(expected)};i=i+1) begin
    reset=1; #1 clk=1; #1 clk=0; reset=0;
    for(j=0;j<128;j=j+1) begin
      valid=1; x=data[i*128+j]; #1 clk=1; #1 clk=0;
    end
    valid=0; repeat({1+pipe}) begin #1 clk=1; #1 clk=0; end
    if (result !== expected[i]) $fatal(1,"stream %d",i);
  end
end endmodule""")
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)
    return len(expected),int((keys.topk(3).values[:,1]>>11==keys.topk(3).values[:,2]>>11).sum())


def main():
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed bits pipeline streams tied errors'.split())
        for seed,w,layouts,test in setup():
            if not seed:
                continue
            h = T.cat([x[:2] for _,x,_ in test])
            b,s = quant(w,8)
            dot = quant(h,8)[0]@b.T
            scale = (4095*s.T/s.max()).round().long()
            for bits in (12,20,24):
                score = encode(dot,scale,bits)
                for pipe in (0,1):
                    out.writerow([seed,bits,pipe,*verify(Path(tmp),bits,pipe,score,layouts['refit']),0])
                    f.flush()


if __name__=='__main__':
    main()
