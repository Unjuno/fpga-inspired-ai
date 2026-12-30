"""Three parallel byte products for the 12 outputs, aligned to the base head."""
from pathlib import Path
import sys
import subprocess
import tempfile
import csv
import json
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage205'))
from bundle import bundled
from lane_bench import T,features,targets,read,banks,quantize,inputs,packed,score,place,hexfile


def data(method,vectors=None):
    h,y,test = features()
    ids,mask = targets(y)
    c,index = read(117,128,4,188)
    _,q,s = packed(c,index)
    x = T.cat([doc[1][:1] for doc in test])
    x = T.cat([x,-x,T.zeros_like(x[:1]),T.ones_like(x[:1]),-T.ones_like(x[:1])])
    if vectors is not None:
        x = vectors
    _,m,v,_ = inputs(x,q,s)
    z = score(v,index)
    act = (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
    _,a,b = next(r for r in banks(117,h) if r[0]==method)
    qa,sa = quantize(a)
    qb,sb = quantize(b)
    mult = round(float(sa*sb/(s.max()*512/1023))*65536)
    assert 96*127*127*mult<2**32
    proj = (act@qb.T).long()*mult
    return act,proj,qb,mult,qa,z,ids,mask,q,m,index


def project(path,act,proj,qb,mult):
    rows = qb.reshape(3,4,96).permute(2,1,0).reshape(-1,3)
    words = [sum((v&255)<<(8*i) for i,v in enumerate(row)) for row in rows.tolist()]
    (path/'projection.hex').write_text(''.join(f'{w:x}\n' for w in words))
    words = [sum((v&255)<<(8*i) for i,v in enumerate(row)) for row in act.reshape(-1,4).tolist()]
    (path/'x.hex').write_text(''.join(f'{w:x}\n' for w in words))
    hexfile(path,'proj.hex',proj,33)
    return (ROOT/'project.v').read_text().replace('MULT',str(mult))


def simulate(path,src,tb):
    (path/'design.v').write_text(src)
    (path/'tb.v').write_text(tb)
    subprocess.run(['iverilog','-g2012','-s','tb','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)


def route(path,root,method,top,fields):
    script = f'read_verilog design.v; synth_ice40 -top {top} -json net.json'
    subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
    with (root/f'rows_{method}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for seed in (1,2,3):
            cells,mhz = place(path,seed)
            ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
            out.writerow([method,seed,cells,ram,mhz,*fields])
            f.flush()


def main(method):
    act,proj,qb,mult,*_ = data(method)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        src = project(path,act,proj,qb,mult)
        tb = f"""module tb;
reg clk=0,start;
reg [31:0] x,words[0:{act.numel()//4-1}];
reg [32:0] refp[0:{proj.numel()-1}];
wire load;
wire [3:0] slot;
wire [32:0] projection;
integer i,j;
project dut(clk,start,x,load,slot,projection);
initial begin
  $readmemh("x.hex",words); $readmemh("proj.hex",refp);
  for(i=0;i<{len(act)};i=i+1) begin
    for(j=0;j<400;j=j+1) begin
      start=j==0; x=j<384 ? words[24*i+j/16] : 0;
      #1 clk=1; #1 clk=0;
      if(load!==(j>=387 && j<399)) $fatal(1,"load %d %d",i,j);
      if(load && (slot!==398-j || projection!==refp[12*i+slot])) $fatal(1,"proj %d %d",i,j);
    end
  end
end endmodule"""
        simulate(path,src,tb)
        route(path,ROOT,method,'project',[len(act),mult,399])


if __name__=='__main__':
    main(sys.argv[1])
