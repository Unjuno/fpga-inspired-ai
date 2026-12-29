"""Emit each distinct nonempty table once and fan it out to the consuming rows."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage142'))
from groups import plan
from fanout import build,run


def tables(groups):
    names = {():"16'sd0"}
    lines = []
    for row in groups:
        for g in row:
            if g in names:
                continue
            name = f't{len(names)}'
            names[g] = name
            pins = ','.join(f'x[{i}]' for i,_ in reversed(g))
            lines += [f'reg signed [5:0] {name};',f'always @* case ({{{pins}}})']
            for k in range(1<<len(g)):
                value = sum(v for j,(_,v) in enumerate(g) if k>>j&1)
                lines.append(f"  {len(g)}'d{k}: {name} = {value};")
            lines.append('endcase')
    for j,row in enumerate(groups):
        a,b,c,d = [names[g] for g in row]
        lines.append(f'wire signed [15:0] value{j} = ({a}+{b})+({c}+{d});')
    return '\n'.join(lines)


def circuit(rows,lanes,mode,groups=None):
    # Reuse the same I/O timing and queues as the Stage 137 control.
    wrapper = build(rows,lanes,4)
    header = wrapper[wrapper.index('module top('):wrapper.index('dot0 unit0(')]
    lines = [header,'''reg [15:0] x;
reg start,init;
always @(posedge clk) begin x <= plane; start <= first; init <= start; end''',
             tables(plan(rows,mode) if groups is None else groups)]
    for j in range(len(rows)):
        lines.append(f"""reg signed [15:0] v{j},sum{j};
always @(posedge clk) begin
  v{j} <= value{j};
  sum{j} <= init ? -v{j} : (sum{j} <<< 1) + v{j};
end
assign dots[{16*j} +: 16] = sum{j};""")
    return '\n'.join(lines+['endmodule'])


if __name__=='__main__':
    run(ROOT,[(n,1,m) for n in (4,8) for m in ('compact','share','lut')],circuit)
