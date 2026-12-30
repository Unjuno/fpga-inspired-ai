"""Replay serialized insertions and queries on actual reference activations."""
from pathlib import Path
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (206,284):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from tags import Tagged,T
from anchors import trial,both
from projection import simulate,route


@T.no_grad()
def main(mode):
    model = trial.make('A',34101,'eager').eval()
    rows = both()[1][::64]
    h = model.emb(rows)
    for block in model.blocks:
        h = block(h)
    hidden = model.norm(h)
    # Force identical tags, exact zero, and both signed extremes.
    extra = T.zeros_like(hidden[:1])
    extra[:,::3,::2] = 1
    extra[:,1::3,::2] = -1
    hidden = T.cat((hidden,extra))
    streams,flags,refs = [],[],[]
    for window in hidden:
        state = Tagged(mode+'4',1)
        live = T.tensor([True])
        for t,x in enumerate(window):
            x = x[None]
            byte = (x/(x.abs().amax().clamp_min(1e-12)/127)).round().int()
            words = ((byte&255)|((x>=0).int()<<8)).flatten().tolist()
            if t:
                slot = int(state.priority(None,None,x)[0][0,0])
                age = int(state.count[0]-1-state.age[0,slot])
                dist = int((state.signature(None,x)-state.tags[0,slot]).abs().sum())
                streams.extend(words)
                flags.append(0)
                refs.append(dist*4+age)
            if t<4 or t%5==0:
                state.remember(live,state.count%4,None,x)
                state.count += 1
                streams.extend(words)
                flags.append(3 if t==0 else 1)
                refs.append(0)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for name,data in [('words',streams),('flags',flags),('refs',refs)]:
            (path/name).write_text(''.join(f'{x:x}\n' for x in data))
        tb = f"""module tb;
reg clk=0,valid=0,ins=0,first=0;
reg [6:0] addr=0;
reg [8:0] x,words[0:{len(streams)-1}];
reg [1:0] flags[0:{len(flags)-1}];
reg [16:0] refs[0:{len(refs)-1}];
wire done; wire [1:0] age; wire [14:0] distance;
integer i,j;
nearest dut(clk,valid,ins,first,addr,x[7:0],x[8],done,age,distance);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("words",words); $readmemh("refs",refs); $readmemh("flags",flags);
  repeat(2) tick;
  for(i=0;i<{len(flags)};i=i+1) begin
    {{first,ins}}=flags[i];
    for(j=0;j<96;j=j+1) begin
      valid=1; addr=j; x=words[i*96+j]; tick;
      if(done!==0) $fatal(1,"early");
    end
    valid=0; tick;
    if(done!==1 || (!ins && {{distance,age}}!==refs[i])) $fatal(1,"query %d",i);
  end
end endmodule"""
        src = (ROOT/'nearest.v').read_text().replace('parameter B=8',f"parameter B={1 if mode=='sign' else 8}")
        simulate(path,src,tb)
        route(path,ROOT,mode,'nearest',[flags.count(0),len(flags)-flags.count(0)])


if __name__=='__main__':
    if len(sys.argv)>1:
        main(sys.argv[1])
    else:
        parts = [(ROOT/f'rows_{m}.csv').read_text() for m in ('sign','byte')]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,queries,inserts\n'+''.join(parts))
