"""Issue the integer head only on tagged cache misses."""
from pathlib import Path
import sys
import subprocess
import tempfile
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage217'))
from hybrid import T,features,trace,read,packed,inputs,score,unique,program,connected,hexfile,route


def main(root=ROOT,lookup=None,latency=3,cache_path=None):
    _,_,docs = features()
    x = T.cat([d[1][:95] for d in docs[:3]])
    t = T.cat([d[2][:95] for d in docs[:3]])
    alt = trace(t,2,256)[0] if lookup is None else lookup(t)
    c,index = read(117,128,4,188)
    _,q,s = packed(c,index)
    _,m,v,_ = inputs(x,q,s)
    pred = score(v,index).argmax(1)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        codes,inv,*_ = unique(index[:21])
        words = program(codes,inv)
        hexfile(path,'program.hex',T.tensor(words),13)
        src = connected(path,q,m,words).replace('module top(','module model(')
        cache = ROOT.parent/'stage216/cache.v' if cache_path is None else cache_path
        wrapper = (ROOT/'skip.v').read_text()
        if latency==4:
            wrapper = wrapper.replace('[2:0] phase','[3:0] phase').replace("3'b001","4'b0001")
            wrapper = wrapper.replace('phase[1:0]','phase[2:0]').replace('phase[2]','phase[3]')
        src += cache.read_text()+wrapper
        act = (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
        packed_x = [sum((val&255)<<(8*i) for i,val in enumerate(row)) for row in act.reshape(-1,4).tolist()]
        (path/'x.hex').write_text(''.join(f'{w:x}\n' for w in packed_x))
        final = T.where(alt>=0,alt,pred)
        cycles = latency+(alt<0).int()*(len(words)+392)
        for name,seq in [('tokens',t),('final',final),('cycles',cycles)]:
            hexfile(path,name,seq,16)
        tb = f"""module tb;
reg clk=0,start,first;
reg [10:0] observed;
reg [31:0] x,words[0:{len(packed_x)-1}];
reg [15:0] tokens[0:{len(t)-1}],final_id[0:{len(t)-1}],cycles[0:{len(t)-1}];
wire [10:0] winner;
wire done;
integer i,j;
top dut(clk,start,first,observed,x,winner,done);
initial begin
  $readmemh("x.hex",words); $readmemh("tokens",tokens);
  $readmemh("final",final_id); $readmemh("cycles",cycles);
  for(i=0;i<{len(t)};i=i+1) begin
    first=i%95==0; observed=first ? 0 : tokens[i-1];
    for(j=0;j<cycles[i];j=j+1) begin
      start=j==0; x=j>={latency} && j<{384+latency} ? words[24*i+(j-{latency})/16] : 0;
      #1 clk=1; #1 clk=0;
      if(dut.launch!==(j=={latency-1} && cycles[i]>{latency})) $fatal(1,"launch %d %d",i,j);
      if(done!==(j==cycles[i]-1)) $fatal(1,"done %d %d",i,j);
    end
    if(winner!==final_id[i]) $fatal(1,"winner %d",i);
  end
end endmodule"""
        (path/'design.v').write_text(src)
        (path/'tb.v').write_text(tb)
        lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
        subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb','-o','sim',
                        'design.v',str(lib),'tb.v'],cwd=path,check=True)
        subprocess.run(['vvp','sim'],cwd=path,check=True)
        route(path,root,'skip','top',[len(t),int(cycles.sum()),int((alt>=0).sum()),int((final==t).sum())])
    (root/'raw.csv').write_text('mode,route,cells,ram,MHz,tokens,cycles,matches,correct\n'+(root/'rows_skip.csv').read_text())


if __name__=='__main__':
    main()
