"""Simulate a streamed upper-bound lane and route on HX8K."""
from pathlib import Path
import sys
import subprocess
import csv
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage198'))
from early import T,features,targets,read,banks,quantize,inputs,packed,score
from budget_route import place


def samples(operands=False):
    h,y,test = features()
    ids,mask = targets(y)
    seed = 117
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    x = T.cat([doc[1][:1] for doc in test])
    x = T.cat([x,-x,T.zeros_like(x[:1])])
    _,_,v,_ = inputs(x,q,s)
    z = score(v,index)
    gap = z[:,ids]-z[:,~mask].amax(1,keepdim=True)
    act = (x/(x.abs().amax(1,keepdim=True).clamp_min(1e-12)/127)).round().int()
    for method,a,b in banks(seed,h):
        qa,sa = quantize(a)
        qb,sb = quantize(b)
        mult = round(float(sa*sb/(s.max()*512/1023))*65536)
        proj = (act@qb.T).long()*mult
        upper = T.maximum(proj*qa.amax(0),proj*qa.amin(0))
        terms = proj[:,None,:]*qa[None,:,:]
        yield method,gap.long(),terms,upper, (proj,qa) if operands else None


def hexfile(path,name,x,bits):
    assert x.min()>=-(1<<(bits-1)) and x.max()<(1<<(bits-1))
    mask = (1<<bits)-1
    (path/name).write_text(''.join(f'{v&mask:x}\n' for v in x.flatten().tolist()))


def verify(path,gap,terms,upper,mode,operands=None,delay=0):
    n = gap.numel()
    margin = (gap<<16)[:,:,None]+T.cat([T.zeros_like(terms[:,:,:1]),terms.cumsum(2)],2)
    remain = upper.flip(1).cumsum(1).flip(1)[:,None,:]
    limit = -remain
    if mode=='full':
        stop = T.zeros_like(terms,dtype=T.bool)
    elif mode=='coarse':
        stop = (margin[:,:,:12]>>24)<(limit>>24)
    else:
        stop = margin[:,:,:12]<limit
    cutoff = T.where(stop,T.arange(12),12).amin(2)
    assert not ((cutoff<12)&(margin[:,:,12]>=0)).any()
    assert margin.abs().max()+remain.abs().max()<2**43
    hexfile(path,'gap',gap,22)
    hexfile(path,'term',terms,44)
    hexfile(path,'bound',remain if mode=='add' else limit,44)
    hexfile(path,'ref',margin[:,:,12],44)
    hexfile(path,'stop',cutoff,5)
    declarations = loads = drive = ''
    ports = 'term'
    if operands is not None:
        proj,qa = operands
        hexfile(path,'projection',proj,33)
        hexfile(path,'weights',qa,8)
        declarations = f"""reg [32:0] projections[0:{proj.numel()-1}],p;
reg [7:0] weights[0:{qa.numel()-1}],w;"""
        loads = '$readmemh("projection",projections); $readmemh("weights",weights);'
        drive = f'p=projections[(i/{gap.size(1)})*12+j]; w=weights[(i%{gap.size(1)})*12+j];'
        ports = 'p,w'
    (path/'tb.v').write_text(f"""module tb;
reg clk=0,start;
reg [21:0] gap[0:{n-1}];
reg [43:0] terms[0:{12*n-1}], bounds[0:{upper.numel()-1}], expected[0:{n-1}];
reg [3:0] stops[0:{n-1}];
reg [21:0] g;
reg [43:0] term,bound;
wire done,rejected;
wire [43:0] score;
integer i,j;
{declarations}
top dut(clk,start,g,{ports},bound,done,rejected,score);
initial begin
  {loads}
  $readmemh("gap",gap); $readmemh("term",terms); $readmemh("bound",bounds);
  $readmemh("ref",expected); $readmemh("stop",stops);
  for(i=0;i<{n};i=i+1) begin
    start=1; g=gap[i]; #1 clk=1; #1 clk=0;
    if(done!==0) $fatal(1,"start");
    start=0;
    for(j=0;j<12+{delay} && !done;j=j+1) begin
      if(j<12) begin
        term=terms[i*12+j]; bound=bounds[(i/{gap.size(1)})*12+j];
        {drive}
      end
      #1 clk=1; #1 clk=0;
      if(done!==(j==11+{delay} || j==stops[i]+{delay})) $fatal(1,"done %d %d",i,j);
    end
    if(rejected!==(stops[i]<12)) $fatal(1,"reject %d",i);
    if(!rejected && score!==expected[i]) $fatal(1,"score %d",i);
  end
end endmodule""")
    subprocess.run(['iverilog','-g2012','-o','sim','design.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)
    cycles = 1+delay+cutoff+(cutoff<12).long()
    return [int(cycles[:24].sum()),int(cycles[24:48].sum()),int(cycles[48:].sum()),int((cutoff<12).sum())]


def main(mode):
    rule = {'full':"1'b0",'add':'optimistic < 0','compare':'acc < bound',
            'coarse':'$signed(acc[43:24]) < $signed(bound[43:24])'}[mode]
    with tempfile.TemporaryDirectory() as tmp,(ROOT/f'rows_{mode}.csv').open('w') as f:
        path = Path(tmp)
        (path/'design.v').write_text((ROOT/'lane.v').read_text().replace('STOP_RULE',rule))
        stats = [(method,verify(path,gap,terms,upper,mode)) for method,gap,terms,upper,_ in samples()]
        script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
        subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
        out = csv.writer(f,lineterminator='\n')
        for route in (1,2,3):
            cells,mhz = place(path,route)
            for method,values in stats:
                out.writerow([mode,method,route,cells,mhz,*values])
            f.flush()


if __name__=='__main__':
    main(sys.argv[1])
