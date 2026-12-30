"""Validate packed little-endian sign tags against the software FIFO."""
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (206,287):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from subsample import Compact,T
from anchors import trial,both
from projection import simulate,route

WIDTHS = (8,16,24,32,48,96)


@T.no_grad()
def main(width):
    model = trial.make('A',34101,'eager').eval()
    h = model.emb(both()[1][::64])
    for block in model.blocks:
        h = block(h)
    hidden = model.norm(h)
    extra = T.zeros_like(hidden[:1])
    extra[:,::3,::2] = 1
    extra[:,1::3,::2] = -1
    streams,flags,refs = [],[],[]
    for window in T.cat((hidden,extra)):
        state = Compact('stride'+str(width),1)
        for t,x in enumerate(window):
            x = x[None]
            sig = state.signature(None,x)[0]
            words = (sig.reshape(-1,8)*(1<<T.arange(8))).sum(1).tolist()
            if t:
                slot = int(state.priority(None,None,x)[0][0,0])
                age = int(state.count[0]-1-state.age[0,slot])
                dist = int((sig-state.tags[0,slot]).abs().sum())
                streams.extend(words)
                flags.append(0)
                refs.append(dist*4+age)
            if t<4 or t%5==0:
                state.remember(T.tensor([True]),state.count%4,None,x)
                state.count += 1
                streams.extend(words)
                flags.append(3 if t==0 else 1)
                refs.append(0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name,data in [('words',streams),('flags',flags),('refs',refs)]:
            (path/name).write_text(''.join(f'{x:x}\n' for x in data))
        tb = f"""module tb;
reg clk=0,valid=0,ins=0,first=0,last=0;
reg [7:0] x,words[0:{len(streams)-1}];
reg [1:0] flags[0:{len(flags)-1}];
reg [8:0] refs[0:{len(refs)-1}];
wire done; wire [1:0] age; wire [6:0] distance;
integer i,j;
nearest dut(clk,valid,ins,first,last,x,done,age,distance);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("words",words); $readmemh("refs",refs); $readmemh("flags",flags);
  repeat(2) tick;
  for(i=0;i<{len(flags)};i=i+1) begin
    {{first,ins}}=flags[i];
    for(j=0;j<{width//8};j=j+1) begin
      valid=1; last=j=={width//8-1}; x=words[i*{width//8}+j]; tick;
      if(done!==0) $fatal(1,"early");
    end
    valid=0; tick;
    if(done!==1 || (!ins && {{distance,age}}!==refs[i])) $fatal(1,"query %d",i);
  end
end endmodule"""
        src = (ROOT/'rotate.v').read_text().replace('parameter W=32',f'parameter W={width}')
        simulate(path,src,tb)
        route(path,ROOT,str(width),'nearest',[flags.count(0),len(flags)-flags.count(0),width//8+1])


if __name__=='__main__':
    if len(sys.argv)>1:
        main(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{w}.csv').read_text() for w in WIDTHS]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('width,route,cells,ram,MHz,queries,inserts,cycles\n'+''.join(parts))
