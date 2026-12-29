"""Map dyadic intervals using address prefix decoding and shared interpolation."""
import ast
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
for stage in (87,88):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from dyadic import Y,lut
from map_silu import run,HEADER


def load():
    with (ROOT.parent/'stage88/knots.csv').open() as f:
        return {(r['mode'],int(r['intervals'])):ast.literal_eval(r['points'])
                for r in csv.DictReader(f)}


def rtl(points):
    k = max((b-a).bit_length()-1 for a,b in zip(points,points[1:]))
    lines = [HEADER,'reg [10:0] y0;', 'reg signed [11:0] slope;',
             f'reg [{k-1}:0] frac;', 'always @* begin','casez (mag[10:0])']
    for a,b in zip(points,points[1:]):
        shift = (b-a).bit_length()-1
        pattern = format(a,'011b')[:11-shift]+'?'*shift
        delta = int(Y[b]-Y[a])%4096
        lines.append(f"""11'b{pattern}: begin
  y0 = 11'd{Y[a]};
  slope = 12'd{delta};
  frac = mag << {k-shift};
end""")
    lines += [f"""endcase
end
wire signed [{k}:0] f = {{1'b0,frac}};
wire signed [23:0] prod = slope * f;
wire signed [23:0] delta = (prod + 24'sd{1<<(k-1)}) >>> {k};
wire [10:0] corr = mag[11] ? 0 : y0 + delta;
always @(posedge clk) result <= base - corr;
endmodule"""]
    return '\n'.join(lines)


if __name__=='__main__':
    plans = load()
    configs = [(m,n,lut(points)) for (m,n),points in plans.items() if n in (16,32)]
    run(configs,ROOT,lambda m,n:rtl(plans[m,n]))
