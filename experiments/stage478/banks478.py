"""Compare stationary accumulator banks with rotating partial sums."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage477'))
from fold477 import T, experiment, fold


def bank(codes,slots,shared):
    src = fold(codes,slots)
    src = src.replace('reg [1:0] phase;',f"""reg [1:0] phase;
reg [{slots.bit_length()-2}:0] write_slot;
always @(posedge clk) begin
    if(reset) write_slot<=0;
    else if(v[2]) write_slot<=write_slot+1'b1;
end""")
    old = """for(n=0;n<S-1;n=n+1) acc[n]<=acc[n+1];
                acc[S-1]<=(f[2] ? 15'sd0 : acc[0])+(en[2] ? product : 14'sd0);"""
    assert old in src
    if shared:
        new = """acc[write_slot]<=(f[2] ? 15'sd0 : acc[write_slot])+
                                 (en[2] ? product : 14'sd0);"""
    else:
        new = """for(n=0;n<S;n=n+1) begin
                    if(write_slot==n) begin
                        if(f[2]) acc[n]<=en[2] ? product : 0;
                        else if(en[2]) acc[n]<=acc[n]+product;
                    end
                end"""
    return src.replace(old,new)


def variants(codes):
    return [(f'{name}{4//s}',bank(codes,s,shared),4+s)
            for s in (2,4) for name,shared in [('mux',True),('local',False)]]


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,T.inference_mode():
        experiment(Path(tmp),ROOT,variants,(4,5,6))
