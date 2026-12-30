"""Move the losing-score comparison off the winner feedback path."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage272'))
from verify import main

MODES = ('taps','taps_pipe','low_pipe','graph_pipe')


def build(mode):
    src = (ROOT.parent/'stage272/select.v').read_text()
    mapping = None
    if mode.startswith('taps'):
        with (ROOT.parent/'stage273/taps.csv').open() as f:
            taps = next(r['taps'] for r in csv.DictReader(f)
                        if r['seed']=='117' and r['layout']=='16_2')
        mapping = []
        for i in range(2048):
            bank = i&31
            for bit,dest in enumerate(taps,5):
                if int(dest) and (i>>bit)&1:
                    bank ^= 1<<(int(dest)-1)
            mapping.append(bank)
        expressions = []
        for out in reversed(range(5)):
            terms = [out]+[i for i,d in enumerate(taps,5) if int(d)==out+1]
            expressions.append(' ^ '.join(f'id[{bit}]' for bit in terms))
        src = src.replace('ROM ? mapping[id] : id[4:0]', '{'+','.join(expressions)+'}')
    if mode=='graph_pipe':
        src = src.replace('ROM=0','ROM=1')
    if mode.endswith('_pipe'):
        src = src.replace('always @(posedge clk) begin','''reg pending,clear;
reg [20:0] delayed;
always @(posedge clk) begin
  pending <= stage2 && occupied;
  clear <= stage2 && begin2;
  delayed <= lost;
  if(clear) rejected <= 0;
  else if(pending && delayed>rejected) rejected <= delayed;''')
        src = src.replace('      rejected <= 0;','').replace(
            '      if(occupied && lost>rejected) rejected <= lost;','')
    return src,mapping


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        src,mapping = build(mode)
        main(mode,ROOT,mapping,src,3 if mode.endswith('_pipe') else 2)
    else:
        parts = [(ROOT/f'rows_{m}.csv').read_text() for m in MODES]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('layout,route,cells,ram,MHz,frames,scores,winners\n'+''.join(parts))
