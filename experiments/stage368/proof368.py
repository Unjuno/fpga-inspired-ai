"""Base case and inductive step of the grant safety invariant."""
from pathlib import Path
import csv
import subprocess
import tempfile
ROOT = Path(__file__).resolve().parent
MODES = ('fixed4','fixed8','ready4','ready8','wait8')

PROPERTIES = """
wire state_ok = count<=16 && (tail-head)==count[3:0] &&
 (!pending || (saved_used>0 && saved_used<=count && saved_used<=saved_width &&
 (saved_width==1 || saved_width==2 || saved_width==4 || saved_width==8) && saved_width<=CAP));
wire legal = !grant_valid || (used>0 && used<=count && used<=width && width<=CAP &&
 (width==1 || width==2 || width==4 || width==8));
reg stalled;
reg [3:0] old_width,old_used,old_head;
reg [5:0] next_count;
always @(posedge clk) begin
 stalled <= grant_valid && !grant_ready;
 old_width <= width;
 old_used <= used;
 old_head <= head;
 next_count <= reset ? 0 : {1'b0,count} + (push && ready) - (grant_valid && grant_ready ? used : 0);
end
wire safe = state_ok && legal && count==next_count &&
 (!stalled || reset || (grant_valid && old_width==width && old_used==used && old_head==head));
endmodule
"""


def main():
    source = (ROOT.parent/'stage367/grant.v').read_text()
    with tempfile.TemporaryDirectory() as tmp, (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow(['mode','case','verified'])
        for i,mode in enumerate(MODES):
            src = source.replace('POLICY=0',f'POLICY={i}').replace('endmodule',PROPERTIES)
            src = src.replace('wire state_ok','(* keep *) wire state_ok').replace('wire safe','(* keep *) wire safe')
            (Path(tmp)/'top.v').write_text(src)
            for case,condition in [('reset','reset'),('step','state_ok')]:
                script = ('read_verilog top.v; prep -top top; sat -seq 2 -set-at 1 '+condition+
                          ' 1 -prove safe 1 -prove-skip 1 -verify')
                subprocess.run(['yowasp-yosys','-q','-p',script],cwd=tmp,check=True)
                out.writerow([mode,case,1])


if __name__=='__main__':
    main()
