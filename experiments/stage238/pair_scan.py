"""Reuse the prefix program for two-candidate rescoring without a full scan."""
from pathlib import Path
import sys
import tempfile
import subprocess
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
for n in (217,235):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from hybrid import T,features,read,packed,inputs,score,unique,program,connected,hexfile,route
from dual import trace


def head(path,q,m,codes,inv,*,model_only=False):
    words = program(codes,inv)
    hexfile(path,'program.hex',T.tensor(words),13)
    base = connected(path,q,m,words)
    assert len(words)==2944
    offset = 0
    cases = []
    for i in range(codes.size(1)):
        group = (inv==i).nonzero().flatten().tolist()
        if len(group)==1:
            cases.append(f"11'd{group[0]}: pointer = 12'd{offset};")
        else:
            default = offset
        offset += 7+len(group)
    assert len(cases)==127 and offset==len(words)
    ports = 'input two,input [10:0] recent,older,'
    base = base.replace('module top(input clk,start,input [31:0] x,','module model(input clk,start,input [31:0] x,'+ports)
    base = base.replace('module head(input clk,we,','module head(input clk,we,'+ports)
    base = base.replace('head back(clk,addr<387,','head back(clk,addr<387,two,recent,older,')
    extra = '''
function [11:0] pointer;
  input [10:0] token;
  begin case(token)
'''+'\n'.join(cases)+f'''
    default: pointer = 12'd{default};
  endcase end
endfunction
reg [11:0] ptr_a,ptr_b,rom_word,id_word;
reg use_id;
wire [11:0] address = two ? (pc[3] ? ptr_b : ptr_a)+pc[2:0] : pc[11:0];
wire [11:0] word_in = use_id ? id_word : rom_word;
wire [13:0] length = two ? 16 : 2944;
'''
    base = base.replace('reg [11:0] word_in;',extra)
    base = base.replace('word_in <= mem[pc];','''ptr_a <= pointer(recent); ptr_b <= pointer(older);
  rom_word <= mem[address];
  use_id <= two && pc[2:0]==7;
  id_word <= {1'b1,pc[3] ? older : recent};''')
    base = base.replace('pc<2944','pc<length').replace('pc==2943','pc==length-1')
    base = base.replace('score==peak && id3<winner','score==peak && !two && id3<winner')
    if model_only:
        return base
    return base+(ROOT.parent/'stage237/dual.v').read_text()+(ROOT/'wrapper.v').read_text()


def main():
    _,_,docs = features()
    x = T.cat([d[1][:95] for d in docs[:4]])
    t = T.cat([d[2][:95] for d in docs[:4]])
    # One extra all-zero feature window exercises recent-first ties.
    x = T.cat([x,T.zeros_like(x[:95])])
    t = T.cat([t,T.tensor(([10,20,30,40,10,20,30,50]*12)[:95])])
    a,_,b,_ = trace(t)
    assert ((b[-95:]>=0)&(a[-95:]>b[-95:])).any()
    c,index = read(117,128,4,188)
    _,q,s = packed(c,index)
    _,m,v,_ = inputs(x,q,s)
    z = score(v,index)
    pos = T.arange(len(t))
    alt = T.where((b>=0)&(z[pos,b.clamp_min(0)]>z[pos,a.clamp_min(0)]),b,a)
    final = T.where(a>=0,alt,z.argmax(1))
    cycles = 4+3336*(a<0).int()+408*(b>=0).int()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        codes,inv,*_ = unique(index[:21])
        src = head(path,q,m,codes,inv)
        act = (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
        packed_x = [sum((val&255)<<(8*i) for i,val in enumerate(row)) for row in act.reshape(-1,4).tolist()]
        (path/'x.hex').write_text(''.join(f'{w:x}\n' for w in packed_x))
        for name,seq in [('tokens',t),('final',final),('cycles',cycles)]:
            hexfile(path,name,seq,16)
        hexfile(path,'scores',z,21)
        tb = f"""module tb;
reg clk=0,start,first;
reg [10:0] observed;
reg [31:0] x,words[0:{len(packed_x)-1}];
reg [15:0] tokens[0:{len(t)-1}],final_id[0:{len(t)-1}],cycles[0:{len(t)-1}];
reg [20:0] scores[0:{z.numel()-1}];
wire [10:0] winner;
wire done;
integer i,j,count;
top dut(clk,start,first,observed,x,winner,done);
initial begin
  $readmemh("x.hex",words); $readmemh("tokens",tokens);
  $readmemh("final",final_id); $readmemh("cycles",cycles); $readmemh("scores",scores);
  for(i=0;i<{len(t)};i=i+1) begin
    first=i%95==0; observed=first ? 0 : tokens[i-1]; count=0;
    for(j=0;j<cycles[i];j=j+1) begin
      start=j==0; x=j>=4 && j<388 ? words[24*i+(j-4)/16] : 0;
      if(j>=391 && dut.head.back.valid[3]) begin
        if(dut.head.back.score!==scores[i*2048+dut.head.back.id3]) $fatal(1,"score %d %d",i,j);
        count=count+1;
      end
      #1 clk=1; #1 clk=0;
      if(done!==(j==cycles[i]-1)) $fatal(1,"done %d %d",i,j);
    end
    if(count!=(cycles[i]==4 ? 0 : cycles[i]==412 ? 2 : 2048)) $fatal(1,"count %d %d",i,count);
    if(winner!==final_id[i]) $fatal(1,"winner %d",i);
  end
end endmodule"""
        (path/'design.v').write_text(src)
        (path/'tb.v').write_text(tb)
        lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
        subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb','-o','sim',
                        'design.v',str(lib),'tb.v'],cwd=path,check=True)
        subprocess.run(['vvp','sim'],cwd=path,check=True)
        route(path,ROOT,'rerank','top',[len(t),int((a<0).sum()),int((b>=0).sum()),int(cycles.sum())])
    (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,tokens,misses,pairs,cycles\n'+(ROOT/'rows_rerank.csv').read_text())


if __name__=='__main__':
    main()
