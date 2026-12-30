"""Interleave terms of two dot products with separate accumulator contexts."""
from pathlib import Path
import sys
import csv
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage510'))
from verify510 import main, dispatcher, fold, ROOT as BASE
from local509 import run, INTERLEAVE, PROFILES, DEPTHS, SEEDS


def mac(codes):
    src = fold(codes,4)
    src = src.replace('input [3:0] mask','input stream,output reg completed,input [3:0] mask')
    src = src.replace('reg init,finish;', '''reg init,finish;
reg held;
reg [2:0] owner;
always @(posedge clk) begin
    if(reset) begin held<=0; owner<=0; completed<=0; end
    else begin
        if(valid) held<=stream;
        owner<={owner[1:0],valid ? stream : held};
        if(v[2] && l[2]) completed<=owner[2];
    end
end''')
    src = src.replace('reg signed [14:0] acc[0:S-1];',
                      'reg signed [14:0] acc[0:2*S-1];')
    src = src.replace('=acc[j];','=completed ? acc[S+j] : acc[j];')
    src = src.replace('n<S;n=n+1) acc[n]<=0;', 'n<2*S;n=n+1) acc[n]<=0;')
    src = src.replace('if(v[2]) begin','''if(v[2] && owner[2]) begin
                for(n=S;n<2*S-1;n=n+1) acc[n]<=acc[n+1];
                acc[2*S-1]<=(f[2] ? 15'sd0 : acc[S])+(en[2] ? product : 14'sd0);
            end else if(v[2]) begin''')
    src = src.replace('input [31:0] din,output ready','input stream,output completed,input [31:0] din,output ready')
    src = src.replace('dot mac(clk,reset,b[2],b[1],b[0],mask', '''reg s1,s2;
always @(posedge clk) begin s1<=stream; s2<=s1; end
dot mac(clk,reset,b[2],b[1],b[0],s2,completed,mask''')
    return src


def design(codes,d,policy):
    assert policy in INTERLEAVE
    src = (BASE/'local.v').read_text().replace('D=16',f'D={d}')
    src = src.replace('output reg [9:0] tag','output [9:0] tag')
    src = src.replace('reg writing,turn,active;', '''reg writing,turn;
reg [8:0] tags[0:1];
wire completed;
assign tag={completed,tags[completed]};''')
    src = src.replace('send_term,term;', 'send_term;')
    i = src.index('wire [1:0] eligible')
    j = src.index('wire ready;',i)
    src = src[:i]+'''wire selected=first[turn] ? turn : !turn;
wire [W-1:0] index={selected,rd[selected]};
wire [1:0] term=index[1:0];
wire valid=|first;
'''+src[j:]
    src = src.replace('term==3,data[index]', 'term==3,selected,completed,data[index]')
    src = src.replace('active<=0; send_term<=0; term<=0;', 'send_term<=0;')
    src = src.replace('tag<=0;', 'tags[0]<=0; tags[1]<=0;')
    i = src.index('            active<=selected;')
    j = src.index('        end\n        for(i=',i)
    flip = '!selected' if policy=='rotate' else '(term==3 ? !selected : selected)'
    src = src[:i]+f'''            turn<={flip};
            if(term==3) tags[selected]<=ids[index>>2];
'''+src[j:]
    return dispatcher('revise')+mac(codes)+src


if __name__=='__main__':
    with (ROOT/'model.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('profile seed depth policy cycles blocked full_stalls changed'.split())
        for profile in PROFILES:
            for seed in SEEDS:
                for d in DEPTHS:
                    for policy in INTERLEAVE:
                        stats = run(d,profile,seed,policy)[1]
                        out.writerow([profile,seed,d,policy,*stats])
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp),ROOT,design,INTERLEAVE,run)
