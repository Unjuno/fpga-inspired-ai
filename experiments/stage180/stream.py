"""Encode each shared prefix once followed by all associated output IDs."""
from pathlib import Path
import csv
import sys
import json
import subprocess
import tempfile
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
for n in (172,178):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from stripe import design,place
from split import T,layout,score,features,inputs


def program(codes,inverse):
    words = []
    for j,code in enumerate(codes.T.tolist()):
        words.extend(sum(v<<(4*k) for k,v in enumerate(code[i:i+3])) for i in range(0,21,3))
        ids = (inverse==j).nonzero().flatten().tolist()
        words.extend(ids)
        words[-1] |= 2048
    return words


def rtl(mult,n):
    core = design(mult,3).replace('module top','module core')
    core = core.replace('reg wr,write,first,valid;', 'reg wr,write,first,valid,tail;')
    core = core.replace('first <= g==0;', 'first <= g==0; tail <= g==7;')
    for j in range(3):
        old = f'always @(posedge clk) if(valid) acc{j} <= first ? q{j} : acc{j}+q{j};'
        assert old in core
        core = core.replace(old,f"""reg signed [20:0] snapshot{j};
always @(posedge clk) if(valid) begin
  if (!tail) acc{j} <= first ? q{j} : acc{j}+q{j};
  snapshot{j} <= acc{j}+q{j};
end""")
    core = core.replace('result <= ((acc0+acc1)+acc2);','result <= ((snapshot0+snapshot1)+snapshot2);')
    assert 'result <= ((snapshot' in core
    return core+f"""
module top(input clk,we,input [8:0] wa,input [14:0] din,
output reg [10:0] winner,output reg done);
(* ram_style="block" *) reg [11:0] mem [0:{n-1}];
initial $readmemh("program.hex",mem);
reg [13:0] pc;
reg [11:0] word_in;
reg [2:0] slot;
reg [4:0] group_in;
reg [14:0] d;
reg write,fetch,final_word;
reg [3:0] valid,last;
reg [10:0] id0,id1,id2,id3;
reg signed [20:0] peak;
wire signed [20:0] score;
wire suffix = slot==7;
wire [11:0] index = write ? {{8'b0,group_in[3:0]}} :
                       suffix ? {{1'b0,word_in[10:0]}} : word_in;
reg [4:0] write_group;
core dot(clk,write,write ? write_group : {{2'b0,slot}},index,d,score);
always @(posedge clk) begin
  write <= we; d <= din; write_group <= wa[8:4]; group_in <= {{1'b0,wa[3:0]}};
  word_in <= mem[pc];
  fetch <= !we && pc<{n};
  final_word <= pc=={n-1};
  id0 <= word_in[10:0]; id1 <= id0; id2 <= id1; id3 <= id2;
  if (we) begin
    pc <= 0; slot <= 0; valid <= 0; last <= 0; done <= 0;
    peak <= 21'h100000; winner <= 0;
  end else begin
    if(pc<{n}) pc <= pc+1;
    if(fetch) slot <= suffix ? (word_in[11] ? 0 : 7) : slot+1;
    valid <= {{valid[2:0],fetch && suffix}};
    last <= {{last[2:0],fetch && final_word}};
    if(valid[3] && (score>peak || (score==peak && id3<winner))) begin
      peak <= score; winner <= id3;
    end
    done <= last[3];
  end
end
endmodule
"""


def verify(path,values,table,words):
    m = len(values)
    for name,seq,mask in [('program',words,4095),('data',table.transpose(0,1).flatten().tolist(),32767),
                          ('expected',values.flatten().tolist(),(1<<21)-1),('best',values.argmax(1).tolist(),2047)]:
        (path/f'{name}.hex').write_text(''.join(f'{v&mask:x}\n' for v in seq))
    tb = f"""module tb;
reg clk=0,we=0;
reg [8:0] wa;
reg [14:0] din,data[0:{384*m-1}];
reg [20:0] expected[0:{2048*m-1}];
reg [10:0] best[0:{m-1}];
wire [10:0] winner;
wire done;
integer i,j;
reg [2047:0] seen;
top dut(clk,we,wa,din,winner,done);
initial begin
  $readmemh("data.hex",data);
  $readmemh("expected.hex",expected);
  $readmemh("best.hex",best);
  for(j=0;j<{m};j=j+1) begin
    we=1; seen=0;
    for(i=0;i<384;i=i+1) begin
      wa=i; din=data[384*j+i]; #1 clk=1; #1 clk=0;
    end
    we=0;
    for(i=0;i<{len(words)+5};i=i+1) begin
      if(dut.valid[3]) begin
        if(seen[dut.id3] || dut.score !== expected[j*2048+dut.id3]) $fatal(1,"score %d %d",j,i);
        seen[dut.id3]=1;
      end
      #1 clk=1; #1 clk=0;
      if(done !== (i=={len(words)+4})) $fatal(1,"valid %d",i);
    end
    if(( &seen ) !== 1 || winner !== best[j]) $fatal(1,"winner %d",j);
  end
end endmodule"""
    (path/'tb.v').write_text(tb)
    lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                    '-o','sim','design.v',str(lib),'tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main():
    _,_,test = features()
    x = T.cat([test[j][1][:1] for j in (0,1,6,15)])
    x = T.cat([x,T.zeros_like(x[:1])])
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed words cycles route ram cells MHz'.split())
        for seed in (117,116):
            _,ids,q,s,codes,inverse,_,_ = layout(seed)
            words = program(codes,inverse)
            table,m,rounded,_ = inputs(x,q,s)
            (path/'design.v').write_text(rtl(m.flatten().tolist(),len(words)))
            verify(path,score(rounded,ids),table,words)
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            for route in (1,2,3):
                cells,mhz = place(path,route)
                ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
                out.writerow([seed,len(words),389+len(words),route,ram,cells,mhz])
                f.flush()


if __name__=='__main__':
    main()
