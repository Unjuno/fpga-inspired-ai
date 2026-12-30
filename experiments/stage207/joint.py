"""Share one input stream across the prefix head and the resident residual bank."""
from pathlib import Path
import sys
import subprocess
import tempfile
from importlib.util import find_spec
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from projection import T,data,project,bundled,route,hexfile
from integrated import design,rtl
from split import unique


def ordered(index,ids,mask):
    codes,inv,*_ = unique(index[:21])
    group = int(inv[ids[0]])
    assert (inv[ids]==group).all()
    words = []
    for i in [j for j in range(len(codes.T)) if j!=group]+[group]:
        code = codes[:,i].tolist()
        words.extend(sum(v<<(4*k) for k,v in enumerate(code[j:j+3])) for j in range(0,21,3))
        words.extend(((inv==i)&~mask).nonzero().flatten().tolist())
        if i==group:
            words.extend(ids.tolist())
        words[-1] |= 2048
    assert len(words)==2944
    return words


def stalled(m,n):
    src = rtl(m.flatten().tolist(),n)
    src = src.replace('module core(input clk,we','module core(input clk,ce,we')
    src = src.replace('module top(input clk,we','module head(input clk,ce,we')
    src = src.replace('output reg [10:0] winner,output reg done);',
                      'output available,output [10:0] id,output signed [20:0] score);')
    src = src.replace('wire signed [20:0] score;', 'assign available = valid[3]; assign id = id3;')
    src = src.replace('core dot(clk,write','core dot(clk,ce,write')
    src = src.replace('always @(posedge clk)', 'always @(posedge clk) if(ce)')
    src = src.replace(".RCLKE(1'b1)",'.RCLKE(ce)').replace(".WCLKE(1'b1)",'.WCLKE(ce)')
    src = src.replace('last <= 0; done <= 0;', 'last <= 0;').replace("peak <= 21'h100000; winner <= 0;",'')
    return src[:src.index('    if(valid[3] &&')]+'  end\nend\nendmodule\n'


def build(path,method,mode='high15_packed',encoder=None,vectors=None):
    act,proj,qb,mult,qa,z,ids,mask,q,m,index = data(method,vectors)
    if encoder is not None:
        qa,decode = encoder(qa)
    words = ordered(index,ids,mask)
    hexfile(path,'program.hex',T.tensor(words),13)
    src = project(path,act,proj,qb,mult)
    src += design(path,q,4).replace('module top','module products')
    src += stalled(m,len(words))
    if mode=='full':
        from resident import build as full_bank
        bank = full_bank(path,qa,'full')
    else:
        bank = bundled(path,qa,mode)
    if encoder is not None:
        bank = decode(path,bank)
    src += bank.replace('module top','module bank')
    src += (ROOT/'joint.v').read_text()
    gap = z[:,ids]-z[:,~mask].amax(1,keepdim=True)
    terms = proj[:,None,:]*qa[None,:,:]
    upper = T.maximum(proj*qa.amax(0),proj*qa.amin(0))
    limit = -upper.flip(1).cumsum(1).flip(1)
    partial = (gap.long()<<16)[:,:,None]+T.cat([T.zeros_like(terms[:,:,:1]),terms.cumsum(2)],2)
    stop = (partial[:,:,:12]>>29)<(limit[:,None,:]>>29)
    if mode=='full':
        stop.zero_()
    cutoff = T.where(stop,T.arange(12),12).amin(2)
    cycles = len(words)+392+(3+cutoff+(cutoff<12).long()).sum(1)
    final = z.long()<<16
    final[:,ids] += terms.sum(2)
    hexfile(path,'base.hex',z,21)
    hexfile(path,'winner.hex',final.argmax(1),12)
    hexfile(path,'cycles.hex',cycles,16)
    hexfile(path,'best.hex',final.amax(1)-(z[:,~mask].amax(1).long()<<16),44)
    return src,cycles,int((final.argmax(1)!=z.argmax(1)).sum())


def verify(path,src,n):
    tb = f"""module tb;
reg clk=0,start;
reg [31:0] x,words[0:{24*n-1}];
reg [20:0] expected[0:{2048*n-1}];
reg [10:0] best[0:{n-1}];
reg [43:0] margin[0:{n-1}];
reg [15:0] cycles[0:{n-1}];
reg [2047:0] seen;
wire [10:0] winner;
wire done;
integer i,j;
top dut(clk,start,x,winner,done);
initial begin
  $readmemh("x.hex",words); $readmemh("base.hex",expected);
  $readmemh("winner.hex",best); $readmemh("cycles.hex",cycles); $readmemh("best.hex",margin);
  for(i=0;i<{n};i=i+1) begin
    seen=0;
    for(j=0;j<cycles[i];j=j+1) begin
      start=j==0; x=j<384 ? words[24*i+j/16] : 0;
      #1;
      if(j>=387 && dut.valid && dut.advance) begin
        if(seen[dut.id] || dut.score!==expected[2048*i+dut.id]) $fatal(1,"base %d %d %d",i,j,dut.id);
        seen[dut.id]=1;
      end
      clk=1; #1 clk=0;
      if(done!==(j==cycles[i]-1)) $fatal(1,"done %d %d %d",i,j,cycles[i]);
    end
    if((&seen)!==1 || winner!==best[i] || dut.best!==margin[i]) $fatal(1,"result %d %d",i,winner);
  end
end endmodule"""
    (path/'design.v').write_text(src)
    (path/'tb.v').write_text(tb)
    lib = Path(find_spec('yowasp_yosys').origin).parent/'share/ice40/cells_sim.v'
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb','-o','sim',
                    'design.v',str(lib),'tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def main(method,root=ROOT,mode='high15_packed'):
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        src,cycles,changed = build(path,method,mode)
        verify(path,src,len(cycles))
        fields = [len(cycles),int(cycles[:24].sum()),int(cycles[24:48].sum()),int(cycles[48]),changed]
        route(path,root,method,'top',fields)


if __name__=='__main__':
    main(sys.argv[1])
