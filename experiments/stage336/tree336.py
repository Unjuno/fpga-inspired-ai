"""Remove age bits from comparisons and vary where validity is applied."""
from pathlib import Path
from functools import partial
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage334'))
from rank334 import design,collect,frontier,cuts,verify,router,timing

MODES = ('sentinel','late','split','cross','onehot')


def tree(mode,levels):
    src = design('narrow',levels)
    start = src.index('wire [7:0] a =')
    end = src.index('always @(posedge clk)',start)
    lines = []
    for i in range(4):
        value = f'rank_key[{i}][7:2]' if mode=='sentinel' else f'lane[{i}].sum'
        lines.append(f'wire [5:0] s{i} = {value};')
    for i,j in ((0,1),(2,3)):
        gate = '' if mode=='sentinel' else f'occupied[{j}] && '
        lines.append(f'wire take{j} = {gate}(s{j}<s{i});')
        lines.append(f'wire [5:0] d{i} = take{j} ? s{j} : s{i};')
    if mode=='cross':
        # Right wins if either valid right entry strictly beats both left entries.
        lines.append('wire right = (occupied[2] && s2<s0 && s2<s1) || (occupied[3] && s3<s0 && s3<s1);')
    else:
        gate = '' if mode=='sentinel' else 'occupied[2] && '
        lines.append(f'wire right = {gate}(d2<d0);')
    if mode=='onehot':
        lines.append('wire [5:0] best = ({6{!right && !take1}} & s0) | ({6{!right && take1}} & s1) | ({6{right && !take3}} & s2) | ({6{right && take3}} & s3);')
    else:
        lines.append('wire [5:0] best = right ? d2 : d0;')
    if mode=='split':
        lines.append("wire [8:0] result = right ? {1'b0,d2,1'b1,take3} : {1'b0,d0,1'b0,take1};")
    else:
        lines.append("wire [8:0] result = {1'b0,best,right,right ? take3 : take1};")
    return (src[:start]+'\n'.join(lines)+'\n'+src[end:]).replace('a<b ? a : b','result')


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        levels = cuts(int(frontier()['40']['mask'])).tolist()
        verify(ROOT,mode,levels,tree(mode,levels),router=partial(router,extra=timing))
    else:
        collect(ROOT,MODES,3)
