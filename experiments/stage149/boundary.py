"""Inline the original row bodies while retaining their separate input registers."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage139'))
from partition import permuted,run


def inline(rows,lanes,mode):
    source = permuted(rows,lanes,mode)
    cores,top = source.split('module top(')
    top = 'module top('+top
    for j in range(len(rows)):
        body = cores.split(f'module dot{j}(',1)[1].split(';',1)[1].split('endmodule',1)[0]
        link = next(s for s in top.splitlines() if s.startswith(f'dot{j} unit{j}('))
        pins = link.split('clk,first,')[1].split(',dots[')[0]
        body = body.replace('x <= data;',f'x <= {pins};')
        top = top.replace(link,f"""generate if (1) begin : row{j}
reg signed [15:0] result;
{body}
assign dots[{16*j} +: 16] = result;
end endgenerate""")
    return top


if __name__=='__main__':
    run(ROOT,[(8,1,m) for m in ('compact','lut')],inline)
