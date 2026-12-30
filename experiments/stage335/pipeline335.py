"""Cut the rank tree and optionally delay distance accumulation."""
from pathlib import Path
import sys
from functools import partial
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage334'))
from rank334 import design,collect,frontier,cuts,verify,router,timing

MODES = ('rank','diff','pop','rank_diff','rank_pop')


def pipeline(mode,levels):
    assert mode in MODES
    src = design('narrow',levels)
    if 'rank' in mode:
        src = src.replace('reg finish;', '''reg finish, ready;
reg [7:0] left, right;''').replace('done <= finish;', '''ready <= finish;
  done <= ready;
  if(finish) begin left <= a; right <= b; end''').replace(
            'if(finish) {distance,age} <= a<b ? a : b;',
            'if(ready) {distance,age} <= left<right ? left : right;')
    if 'diff' in mode or 'pop' in mode:
        signal = 'diff' if 'diff' in mode else 'pop'
        width = 8 if signal=='diff' else 4
        src = src.replace('reg [3:0] occupied;', 'reg [3:0] occupied; reg add, pending;')
        src = src.replace('finish <= valid && last;', '''pending <= valid && last;
  finish <= pending;
  add <= valid && !insert;''')
        start = src.index(f'wire [{width-1}:0] {signal} = ')
        end = src.index(';',start)
        expr = src[start:end].split(' = ')[1]
        src = src[:start]+f'reg [{width-1}:0] {signal};\n  always @(posedge clk) {signal} <= {expr}'+src[end:]
        src = src.replace('else if(valid && !insert) sum','else if(add) sum')
    return src


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        levels = cuts(int(frontier()['40']['mask'])).tolist()
        verify(ROOT,mode,levels,pipeline(mode,levels),router=partial(router,extra=timing),
               extra_cycles=len(mode.split('_')))
    else:
        collect(ROOT,MODES,3)
