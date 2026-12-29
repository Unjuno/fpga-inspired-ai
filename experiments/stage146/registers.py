"""Factor only the input registers out of Stage 139's individual row cores."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage139'))
from partition import permuted,run


def central(rows,lanes,mode):
    text = permuted(rows,lanes,mode)
    local = '''reg [15:0] x;
reg start;
always @(posedge clk) begin x <= data; start <= first; end'''
    assert text.count(local)==len(rows)
    text = text.replace(local,'wire [15:0] x = data; wire start = first;')
    assert text.count('plane[')==16*len(rows)+1
    text = text.replace('plane[','shared_x[').replace('assign shared_x[i]','assign plane[i]')
    text = text.replace('(clk,first,{','(clk,shared_start,{')
    marker = 'wire [15:0] plane;'
    assert text.count(marker)==1 and text.count('(clk,shared_start,{')==len(rows)
    return text.replace(marker,marker+'''
reg [15:0] shared_x;
reg shared_start;
always @(posedge clk) begin shared_x <= plane; shared_start <= first; end''')


if __name__=='__main__':
    run(ROOT,[(n,1,m) for n in (4,8) for m in ('compact','lut')],central)
