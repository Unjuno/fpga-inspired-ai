"""Feed integrated RTL its own greedy winners with precomputed feature vectors."""
from pathlib import Path
import subprocess
import sys
import tempfile
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
for n in (238,245):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from mapping import Mapped,both,rank
from guard import trial
from pair_scan import T,read,packed,inputs,score,unique,head,hexfile,route


@T.no_grad()
def main():
    prompts = both()[1][::64,:64].contiguous()
    states = [Mapped(p,'8') for p in prompts.tolist()]
    model = trial.make('A',34101,'eager').eval()
    c,index = read(117,128,4,188)
    _,q,s = packed(c,index)
    seq = prompts
    steps = []
    weak = 0
    for _ in range(32):
        h = model.emb(seq)
        for block in model.blocks:
            h = block(h)
        x = model.norm(h[:,-1])
        _,m,v,_ = inputs(x,q,s)
        z = score(v,index)
        winners,cycles = [],[]
        for state,row in zip(states,z):
            alt,take = rank(state,row)
            weak += int(state.pair()[0]>=0 and not take)
            cycles.append(2+(3336 if not take else 408 if state.pair()[2]>=0 else 0))
            token = alt if take else int(row.argmax())
            winners.append(token)
            state.hist.append(token)
        steps.append((x,z,T.tensor(winners),T.tensor(cycles)))
        seq = T.cat((seq,T.tensor(winners)[:,None]),1)
    x,z,final,cycles = [T.stack(items,1).flatten(0,1) for items in zip(*steps)]
    print(len(final),weak,cycles.unique(return_counts=True),flush=True)
    assert weak and len(cycles.unique())==3
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        codes,inv,*_ = unique(index[:21])
        src = head(path,q,m,codes,inv,model_only=True)
        src += (ROOT.parent/'stage246/direct.v').read_text()+(ROOT/'wrapper.v').read_text()
        act = (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
        packed_x = [sum((val&255)<<(8*i) for i,val in enumerate(row)) for row in act.reshape(-1,4).tolist()]
        (path/'x.hex').write_text(''.join(f'{w:x}\n' for w in packed_x))
        for name,seq in [('tokens',prompts),('final',final),('cycles',cycles)]:
            hexfile(path,name,seq,16)
        hexfile(path,'scores',z,21)
        tb = f"""module tb;
reg clk=0,start,first,prefill,predict;
reg [10:0] observed;
reg [31:0] x,words[0:{len(packed_x)-1}];
reg [15:0] tokens[0:{prompts.numel()-1}],final_id[0:{len(final)-1}],cycles[0:{len(final)-1}];
reg [20:0] scores[0:{z.numel()-1}];
wire [10:0] winner;
wire done;
integer i,j,k,count;
top dut(clk,start,first,prefill,predict,observed,x,winner,done);
initial begin
  $readmemh("x.hex",words); $readmemh("tokens",tokens);
  $readmemh("final",final_id); $readmemh("cycles",cycles); $readmemh("scores",scores);
  for(i=0;i<{len(final)};i=i+1) begin
    prefill=i%32==0; predict=0; count=0;
    if(prefill) begin
      for(k=1;k<63;k=k+1) begin
        first=k==1; observed=tokens[(i/32)*64+k];
        for(j=0;j<(first ? 258 : 2);j=j+1) begin
          start=j==0; #1 clk=1; #1 clk=0;
          if(done!==0) $fatal(1,"early");
        end
      end
      observed=tokens[(i/32)*64+63];
    end else observed=winner;
    first=0; predict=1;
    for(j=0;j<cycles[i];j=j+1) begin
      start=j==0; x=j>=2 && j<386 ? words[24*i+(j-2)/16] : 0;
      if(j>=389 && dut.head.back.valid[3]) begin
        if(dut.head.back.score!==scores[i*2048+dut.head.back.id3]) $fatal(1,"score %d %d",i,j);
        count=count+1;
      end
      #1 clk=1; #1 clk=0;
      if(done!==(j==cycles[i]-1)) $fatal(1,"done %d %d",i,j);
    end
    if(count!=(cycles[i]==2 ? 0 : cycles[i]==410 ? 2 : 2048)) $fatal(1,"count %d %d",i,count);
    if(winner!==final_id[i]) $fatal(1,"winner %d",i);
  end
end endmodule"""
        (path/'design.v').write_text(src)
        (path/'tb.v').write_text(tb)
        lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
        subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb','-o','sim',
                        'design.v',str(lib),'tb.v'],cwd=path,check=True)
        subprocess.run(['vvp','sim'],cwd=path,check=True)
        route(path,ROOT,'integrated','top',[len(final),weak,int((cycles==3338).sum()),
              int((cycles==410).sum()),int(cycles.sum())+len(prompts)*(124+256)])
    (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,tokens,weak,full,pairs,cycles\n'+
                                (ROOT/'rows_integrated.csv').read_text())


if __name__=='__main__':
    main()
