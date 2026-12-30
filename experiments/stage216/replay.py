"""Replay every window through the cache, checking tags and update visibility."""
from pathlib import Path
import sys
import tempfile
import csv
ROOT = Path(__file__).resolve().parent
for n in (206,215):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from history import T,features,datasets,trace
from projection import simulate,route,hexfile


def independent(seq):
    # Split tag from address using a different representation than the RTL.
    last = {}
    out = []
    for j in range(len(seq)):
        if j<2:
            out.append(-1)
            continue
        context = seq[j-2:j]
        slot = (context[0]+8*context[1])&255
        i = last.get(slot)
        out.append(seq[i] if i is not None and seq[i-2:i]==context else -1)
        last[slot] = j
    return out


def main(root=ROOT,lookup=None,clear=256,latency=3,source=None):
    _,_,test = features()
    checks = []
    for dataset,_,t in datasets(test):
        if lookup is None:
            alt,_ = trace(t,2,256)
            expected = T.tensor([v for seq in t.view(-1,95).tolist() for v in independent(seq)])
            assert T.equal(alt,expected)
        else:
            alt = lookup(t)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            hexfile(path,'tokens',t,12)
            hexfile(path,'alt',alt,12)
            tb = f"""module tb;
reg clk=0,start,first;
reg [10:0] observed;
reg [11:0] tokens[0:{len(t)-1}],alt[0:{len(t)-1}];
wire hit;
wire [10:0] suggestion;
integer i;
cache dut(clk,start,first,observed,hit,suggestion);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("tokens",tokens); $readmemh("alt",alt);
  for(i=0;i<{len(t)};i=i+1) begin
    first=i%95==0; observed=first ? 0 : tokens[i-1];
    start=1; tick; start=0;
    if(first) repeat({clear}) tick; else repeat({latency-1}) tick;
    if(hit!==(alt[i]!=4095) || (hit && suggestion!==alt[i])) $fatal(1,"cache %d",i);
  end
end endmodule"""
            simulate(path,source or (root/'cache.v').read_text(),tb)
            checks.append((dataset,len(t),int((alt>=0).sum())))
            if dataset=='stage124':
                route(path,root,'cache','cache',[])
    with (root/'rows_cache.csv').open() as f:
        routes = list(csv.reader(f))
    with (root/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('method route cells ram MHz dataset tokens hits'.split())
        for row in routes:
            for check in checks:
                out.writerow([*row,*check])


if __name__=='__main__':
    main()
