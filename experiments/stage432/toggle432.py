"""Count known RTL transitions on allocator registers and shared links."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
for n in (422,428,431):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
import pool422
import free428
import bypass431

COUNTER="""
integer meta=0, links=0, unknowns=0;
integer m,j,k;
reg [N-1:0] prev_meta,cur_meta;
reg [P-1:0] prev_link[0:S-1];
task snapshot;
begin
    prev_meta=META;
    for(j=0;j<S;j=j+1) prev_link[j]=dut.link[j];
end
endtask
task compare_bits;
begin
    cur_meta=META;
    for(m=0;m<N;m=m+1)
        if((prev_meta[m]^cur_meta[m])===1'b1) meta=meta+1;
        else if((prev_meta[m]^cur_meta[m])===1'bx) unknowns=unknowns+1;
    for(j=0;j<S;j=j+1)
        for(k=0;k<P;k=k+1)
            if((prev_link[j][k]^dut.link[j][k])===1'b1) links=links+1;
            else if((prev_link[j][k]^dut.link[j][k])===1'bx) unknowns=unknowns+1;
end
endtask
"""


def testbench(slots,mode,cycles):
    p=(slots-1).bit_length()
    meta,n={
        'base':('dut.available',slots),
        'bypass':('dut.available',slots),
        'eager':('{dut.first,dut.used}',2*p+1),
        'lazy':('{dut.first,dut.used,dut.virgin}',3*p+2)
    }[mode]
    counter=f'localparam N={n},P={p},S={slots};\n'+COUNTER.replace('META',meta)
    tb=pool422.TB.replace('CYCLES',str(cycles)).replace('initial begin',counter+'initial begin')
    tb=tb.replace('#1 clk=1; #1 clk=0;', '''if(!reset) snapshot;
        #1 clk=1; #1 clk=0;
        if(!reset) compare_bits;''')
    return tb.replace('end\nendmodule','''    f=$fopen("counts","w");
    $fdisplay(f,"%d %d %d",meta,links,unknowns);
    $fclose(f);
end
endmodule''')


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('slots mode active_cycles allocator_flips link_flips unknown_pairs'.split())
        for s in (12,24):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                cycles=pool422.vectors(path,s)[0]
                for mode,src in [('base',pool422.design(s,0)),('bypass',bypass431.design(s)),
                                 ('eager',free428.design(s,0)),('lazy',free428.design(s,1))]:
                    pool422.simulate(path,src,testbench(s,mode,cycles))
                    w.writerow([s,mode,cycles-64,*(path/'counts').read_text().split()])
                    f.flush()
