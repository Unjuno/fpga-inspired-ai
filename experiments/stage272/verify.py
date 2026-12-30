"""Exercise bank forwarding, tie order and the global rejection cutoff."""
from pathlib import Path
import sys
import random
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (206,271):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from coloring import fit
from partition import T,trial,both,read,packed,unique,tables
from projection import simulate,route


def write(path,name,data,bits):
    (path/name).write_text(''.join(f'{int(v)&((1<<bits)-1):x}\n' for v in data))


@T.no_grad()
def main(mode,root=ROOT,custom=None,source=None,drain=2,ways=1):
    mapping = [i%(32//ways) for i in range(2048)]
    if custom is not None:
        mapping = custom
    elif mode.startswith('graph'):
        for pos,i in enumerate(fit(117)[32,'graph'].tolist()):
            mapping[i] = pos//64
    model = trial.make('A',34101,'eager').eval()
    c,index = read(117,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    seq = both()[1][::64]
    _,z = next(tables(seq,model,q,s,index,codes,inv))
    frames = z[:,::16].reshape(-1,2048).tolist()
    rng = random.Random(272)
    frames += [[v]*2048 for v in (0,-1048576,1048575)]
    frames += [[rng.randrange(-1048576,1048576) for _ in range(2048)] for _ in range(3)]
    stream,answers,cuts = [],[],[]
    for j,scores in enumerate(frames):
        order = list(range(2048))
        rng.shuffle(order)
        if j%2:
            order.sort(key=lambda i:mapping[i])
        stream.extend(((scores[i]&2097151)<<11)|i for i in order)
        winners = [[] for _ in range(32//ways)]
        rejected = []
        for i in sorted(range(2048),key=lambda i:(-scores[i],i)):
            if len(winners[mapping[i]])==ways:
                rejected.append(scores[i])
            else:
                winners[mapping[i]].append(i)
        answers.extend(winners[b][w] for w in range(ways) for b in range(32//ways))
        cuts.append(max(rejected))
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        write(path,'map.hex',mapping,5)
        write(path,'words',stream,32)
        write(path,'ids',answers,11)
        write(path,'cuts',cuts,21)
        tb = f"""module tb;
reg clk=0,valid=0,first=0;
reg [31:0] word=0,words[0:{len(stream)-1}];
reg [10:0] ids[0:{len(answers)-1}];
reg [20:0] cuts[0:{len(cuts)-1}];
reg [4:0] probe=0;
wire [10:0] winner;
wire [20:0] cutoff;
integer i,j;
selector dut(clk,valid,first,word[10:0],word[31:11],probe,winner,cutoff);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("words",words); $readmemh("ids",ids); $readmemh("cuts",cuts);
  repeat({drain}) tick;
  for(i=0;i<{len(frames)};i=i+1) begin
    for(j=0;j<2048;j=j+1) begin
      valid=1; first=j==0; word=words[i*2048+j]; tick;
    end
    valid=0; first=0; repeat({drain}) tick;
    if(cutoff!==cuts[i]) $fatal(1,"cutoff %d %h %h",i,cutoff,cuts[i]);
    for(j=0;j<32;j=j+1) begin
      probe=j; tick;
      if(winner!==ids[i*32+j]) $fatal(1,"ID %d %d",i,j);
    end
  end
end endmodule"""
        src = source or (ROOT/'select.v').read_text().replace('ROM=0',f"ROM={int(mode=='graph')}")
        simulate(path,src,tb)
        route(path,root,mode,'selector',[len(frames),len(stream),len(answers)])


if __name__=='__main__':
    if len(sys.argv)>1:
        main(sys.argv[1])
    else:
        parts = [(ROOT/f'rows_{m}.csv').read_text() for m in ('low','graph')]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('layout,route,cells,ram,MHz,frames,scores,winners\n'+''.join(parts))
