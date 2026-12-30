"""Compare rank logic against a complete eight-lane mask table."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from projection import simulate,route

TB="""module tb;
reg clk=0;
reg [7:0] valid;
wire [27:0] mapping;
compact dut(clk,valid,mapping);
integer i,j,k;
reg [7:0] previous;
initial begin
    for(i=0;i<=256;i=i+1) begin
        valid=i;
        #1 clk=1; #1 clk=0;
        if(i>0) begin
            k=0;
            for(j=0;j<8;j=j+1)
                if(previous[j]) begin
                    if(mapping[k*3 +: 3]!==j[2:0]) $fatal(1,"index %d",i);
                    k=k+1;
                end
            if(mapping[27:24]!==k[3:0]) $fatal(1,"count %d",i);
            for(j=k;j<8;j=j+1)
                if(mapping[j*3 +: 3]!==0) $fatal(1,"padding %d",i);
        end
        previous=valid;
    end
end
endmodule
"""


def encode(mask):
    lanes=[i for i in range(8) if mask&(1<<i)]
    return (len(lanes)<<24)+sum(lane<<(3*j) for j,lane in enumerate(lanes))


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('method,seed,cells,ram,mhz,masks\n')
        for name in ('rank','rom'):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                (path/'map.hex').write_text(''.join(f'{encode(m):07x}\n' for m in range(256)))
                simulate(path,(ROOT/f'{name}.v').read_text(),TB)
                route(path,path,name,'compact',[256])
                f.write((path/f'rows_{name}.csv').read_text())
                f.flush()
