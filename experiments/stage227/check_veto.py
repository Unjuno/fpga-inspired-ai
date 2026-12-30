"""Exercise the eight-ID repetition filter on natural and adversarial histories."""
from pathlib import Path
import sys
import tempfile
import csv
ROOT = Path(__file__).resolve().parent
for n in (206,226):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from veto import blocked
from guard import corpus
from projection import simulate,route


def main():
    _,truth = corpus()
    seqs = truth[:,64:].tolist()+[[0]*32,[2047]*32,[0,2047]*16,[1,1,2,1,1,3,1,1]*4]
    vectors = []
    checks = hits = 0
    for j,seq in enumerate(seqs):
        vectors.append(1<<24)
        prior = []
        for i,v in enumerate(seq):
            ban = blocked(prior,3,8)
            candidates = set(range(2048)) if j>=len(truth) else set(prior[-8:]+[v,0,2047])
            for token in sorted(candidates):
                vectors.append((token<<1)+int(token in ban))
                checks += 1
                hits += token in ban
            vectors.append((1<<23)+(v<<12))
            prior.append(v)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/'vectors.hex').write_text(''.join(f'{v:x}\n' for v in vectors))
        tb = f"""module tb;
reg clk=0;
reg [24:0] vectors[0:{len(vectors)-1}],v;
wire forbidden;
integer i;
veto dut(clk,v[24],v[23],v[22:12],v[11:1],forbidden);
initial begin
  $readmemh("vectors.hex",vectors);
  for(i=0;i<{len(vectors)};i=i+1) begin
    v=vectors[i]; #1 clk=1; #1 clk=0;
    if(!v[24] && !v[23] && forbidden!==v[0]) $fatal(1,"vector %d",i);
  end
end endmodule"""
        simulate(path,(ROOT/'veto.v').read_text(),tb)
        route(path,ROOT,'short3','veto',[len(seqs),checks,hits])
    (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,sequences,checks,blocked\n'+(ROOT/'rows_short3.csv').read_text())


if __name__=='__main__':
    main()
