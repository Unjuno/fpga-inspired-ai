"""Allow the next tag to start during result retirement."""
from pathlib import Path
import sys
import random
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage335'))
from pipeline335 import pipeline,design,collect,frontier,cuts,router,timing
sys.path.insert(0,str(ROOT.parent/'stage336'))
from tree336 import tree
from thresholds import pack,simulate

MODES = ('narrow','rank','rank_diff','rank_pop','cross','onehot')


def stream(mode,levels):
    if mode in ('cross','onehot'):
        src = tree(mode,levels)
    else:
        src = design(mode,levels) if mode=='narrow' else pipeline(mode,levels)
    active = 'add' if '_' in mode else '(valid && !insert)'
    assert src.count('if(finish) sum <= 0;')==1
    return src.replace('if(finish) sum <= 0;',f'if(finish) sum <= {active} ? pop : 0;')


def vectors(levels,latency):
    rng = random.Random(337)
    words,checks = [],{}
    stored = []
    queries = 0
    for i in range(1024):
        first = i%64==0
        insert = first or i%7 in (1,4)
        if first:
            stored.clear()
        # Repeated tags, extreme distances, then random signed bytes.
        row = [(-128 if i%2 else 127)]*32 if i%64<12 else [rng.randrange(-128,128) for _ in levels]
        tag = [int(x>=v) for x,v in zip(row,levels)]
        if insert:
            stored = [tag]+stored[:3]
            answer = 0
        else:
            queries += 1
            answer = min(4*sum(a!=b for a,b in zip(tag,y))+age for age,y in enumerate(stored))
        for j in range(4):
            if i>=512:
                words.extend([0]*rng.randrange(3))
            word = pack(row[8*j:8*j+8])
            flags = j | (int(j==3)<<2) | (int(first)<<3) | (int(insert)<<4) | 32
            words.append(word | (flags<<64))
        checks[len(words)-1+latency-4] = 1024 | (int(not insert)<<9) | answer
    words.extend([0]*(latency-4))
    assert len(checks)==1024
    return [(w | (checks.get(i,0)<<70)) for i,w in enumerate(words)],queries


def run(mode):
    levels = cuts(int(frontier()['40']['mask'])).tolist()
    latency = 5 if mode in ('narrow','cross','onehot') else 5+len(mode.split('_'))
    vectors_in,queries = vectors(levels,latency)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        (path/'vec').write_text(''.join(f'{v:x}\n' for v in vectors_in))
        tb = f"""module tb;
reg clk=0,valid=0,ins=0,first=0,last=0;
reg [1:0] addr;
reg [63:0] data;
reg [80:0] vec[0:{len(vectors_in)-1}];
reg expect_done,query;
reg [8:0] answer;
wire done; wire [1:0] age; wire [6:0] distance;
integer i;
top dut(clk,valid,ins,first,last,{{2'b0,addr}},data,done,age,distance);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("vec",vec);
  repeat(5) tick;
  for(i=0;i<{len(vectors_in)};i=i+1) begin
    {{expect_done,query,answer,valid,ins,first,last,addr,data}}=vec[i];
    tick;
    if(done!==expect_done || (query && {{distance,age}}!==answer)) $fatal(1,"cycle %d",i);
  end
end endmodule"""
        simulate(path,stream(mode,levels),tb)
        router(path,ROOT,mode,'top',[4096,queries,latency],extra=timing)


if __name__=='__main__':
    if len(sys.argv)>1:
        assert sys.argv[1] in MODES
        run(sys.argv[1])
    else:
        collect(ROOT,MODES,3)
