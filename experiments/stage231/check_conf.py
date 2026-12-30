"""Compare two-bit counter placement with writable and frozen successor RAM."""
from pathlib import Path
import sys
import csv
import tempfile
ROOT = Path(__file__).resolve().parent
for n in (206,230):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from admission import Admission
from adaptive import T,Predictor
from projection import features,hexfile,simulate,route
from gates import datasets


def reference(t,mode):
    stream = []
    for seq in t.view(-1,95).tolist():
        if mode.startswith('frozen'):
            state = Admission([],mode)
        else:
            state = Predictor([],mode=='local','freeze')
        for i,token in enumerate(seq):
            alt,take = state.choose()
            stream.append(alt if take else -1)
            state.observe(token,token,i>=63)
    return T.tensor(stream)


def design(mode):
    rule = 'hit3 ? conf3[1] : conf2[1]' if mode.endswith('local') else 'shared_count[1]'
    admit = 'prefill' if mode.startswith('frozen') else "1'b1"
    return (ROOT/'confidence.v').read_text().replace('ADMIT_RULE',admit).replace('CONF_RULE',rule)


def main(mode):
    _,_,test = features()
    stats = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        for dataset,_,t in datasets(test):
            alt = reference(t,mode)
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
    if(first) repeat(128) tick; else repeat(3) tick;
    if(hit!==(alt[i]!=4095) || (hit && suggestion!==alt[i])) $fatal(1,"cache %d",i);
  end
end endmodule"""
            simulate(path,design(mode),tb)
            selected = alt.view(-1,95)[:,63:]
            target = t.view(-1,95)[:,63:]
            stats.extend([target.numel(),int((selected>=0).sum()),int((selected==target).sum())])
        route(path,ROOT,mode,'cache',stats)


if __name__=='__main__':
    main(sys.argv[1])
