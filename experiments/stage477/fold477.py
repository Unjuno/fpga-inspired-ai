"""Fold four dot products over a shared, backpressured coded link."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage473'))
from early473 import T, early


def fold(codes,slots):
    assert slots in (1,2,4)
    src = early(codes,'ahead')
    head = src[src.index('module head('):]
    head = head.replace('input [31:0] din,','input [31:0] din,output ready,')
    head = head.replace('reg [31:0] x;',f"""reg [1:0] remaining;
assign ready=!reset && remaining==0;
wire accept=valid && ready;
always @(posedge clk) begin
    if(reset) remaining<=0;
    else if(accept) remaining<={slots-1};
    else if(remaining!=0) remaining<=remaining-1;
end
reg [31:0] x;""").replace('{valid,first,last}','{accept,first,last}').replace('if(valid) x','if(accept) x')
    return (ROOT/'fold.v').read_text().replace('S=2',f'S={slots}')+head


def variants(codes):
    return [(f'p{4//s}',fold(codes,s),4+s) for s in (1,2,4)]

import csv
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from early473 import Decoder, build, corpus, operands, frozen, fields, simulate, measure, HEADER
from combined458 import pack, encoded

TB = """module tb;
reg clk=0,reset=1,valid,first,last;
reg [31:0] din;
wire ready,result;
wire [31:0] bus;
wire [59:0] sums;
head dut(clk,reset,valid,first,last,din,ready,bus,result,sums);
reg [31:0] words[0:BEATS-1],codes[0:BEATS-1];
reg [59:0] expected[0:BEATS/4-1];
integer pause_until=0,i,j=0,k=0,free_at=0,due[0:BEATS/4-1],accepted=-10,idx,fd;
initial begin
    $readmemh("words.hex",words);
    $readmemh("codes.hex",codes);
    $readmemh("sums.hex",expected);
    #1 clk=1; #1 clk=0; reset=0;
    for(i=0;k<BEATS/4;i=i+1) begin
        valid=j<BEATS && i>=pause_until;
        first=j%4==0; last=j%4==3;
        din=valid ? words[j] : 0;
        #1;
        if(ready!==(i>=free_at)) $fatal(1,"ready %d",i);
        if(valid && ready) begin
            if(last) due[j/4]=i+LATENCY;
            free_at=i+SLOTS;
        end
        clk=1; #1 clk=0;
        if(i==accepted+1 && bus!==codes[idx]) $fatal(1,"bus %d",i);
        if(valid && i+SLOTS==free_at) begin
            accepted=i; idx=j; j=j+1;
            if(GAPS && j%7==0) pause_until=i+SLOTS+2;
        end
        if(result!==(k<j/4 && due[k]==i)) $fatal(1,"result %d",i);
        if(result) begin
            if(sums!==expected[k]) $fatal(1,"sum %d",k);
            k=k+1;
        end
        if(i>BEATS*10) $fatal(1,"timeout");
    end
    fd=$fopen("cycles","w"); $fdisplay(fd,"%d",i); $fclose(fd);
end
endmodule
"""


def verify(path,src,data,order,codes,slots,latency,gaps,bench=TB):
    words = pack(fields(data,order))
    sums = ((data[2].reshape(-1,4)&32767)<<(15*np.arange(4))).sum(1)
    np.savetxt(path/'words.hex',words,fmt='%08x')
    np.savetxt(path/'codes.hex',encoded(data,order,codes),fmt='%08x')
    np.savetxt(path/'sums.hex',sums,fmt='%015x')
    tb = bench.replace('BEATS',str(len(words))).replace('SLOTS',str(slots))
    simulate(path,src,tb.replace('LATENCY',str(latency)).replace('GAPS',str(gaps)))
    cycles = int((path/'cycles').read_text())
    if not gaps and bench==TB:
        assert cycles==(len(words)-1)*slots+latency+1
    return cycles


def experiment(path,root,designs,seeds):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (root/'raw.csv').open('w') as f, ThreadPoolExecutor(3) as pool:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(HEADER+['latency','slots','cycles','gap_cycles'])
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            data = operands(dec,test,1,8)
            for mode,src,latency in designs(codes):
                slots = 4//int(mode[-1])
                times = [verify(path,src,data,order,codes,slots,latency,g) for g in (0,1)]
                subprocess.run(['yowasp-yosys','-q','-p',
                                'read_verilog design.v; synth_ice40 -top head -json net.json'],
                               cwd=path,check=True)
                net = json.loads((path/'net.json').read_text())
                for row in pool.map(measure,[(net,p,mode) for p in seeds]):
                    out.writerow([head,*row,latency,slots,*times])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,T.inference_mode():
        experiment(Path(tmp),ROOT,variants,(4,5,6))
