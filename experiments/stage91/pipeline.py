"""Pipeline the prefix decoder, multiplier and correction path."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage89'))
from map_tree import load,rtl,lut,run


def piped(points):
    src = rtl(points)
    k = max((b-a).bit_length()-1 for a,b in zip(points,points[1:]))
    insert = f"""reg signed [11:0] slope_q;
reg [{k-1}:0] frac_q;
reg [10:0] y_q, y_qq;
reg [16:0] base_q, base_qq;
reg skip_q, skip_qq;
reg signed [23:0] prod;
wire signed [{k}:0] f = {{1'b0,frac_q}};
always @(posedge clk) begin
  slope_q <= slope;
  frac_q <= frac;
  y_q <= y0;
  y_qq <= y_q;
  base_q <= base;
  base_qq <= base_q;
  skip_q <= mag[11];
  skip_qq <= skip_q;
  prod <= slope_q * f;
end
"""
    src = src[:src.index(f'wire signed [{k}:0] f')] + insert + src[src.index('wire signed [23:0] delta'):]
    return src.replace('mag[11] ? 0 : y0','skip_qq ? 0 : y_qq').replace('base - corr','base_qq - corr')


if __name__=='__main__':
    plans = load()
    configs = [(m,n,lut(points)) for (m,n),points in plans.items() if n in (16,32)]
    run(configs,ROOT,lambda m,n:piped(plans[m,n]),latency=4)
