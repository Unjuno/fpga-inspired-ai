"""Route the map with a registered descriptor gather as its consumer."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage436'))
from map436 import encode,simulate,route

TB="""module tb;
reg clk=0;
reg [7:0] valid;
reg [55:0] ids;
wire [55:0] packed_ids;
wire [3:0] count;
gather dut(clk,valid,ids,packed_ids,count);
reg [55:0] want[0:1025];
integer size[0:1025];
integer i,j,k;
initial begin
    for(i=0;i<1026;i=i+1) begin
        valid=i;
        k=0; want[i]=0;
        for(j=0;j<8;j=j+1) begin
            ids[j*7 +: 7]=(i*17+j*13+i/256)%128;
            if(valid[j]) begin
                want[i][k*7 +: 7]=ids[j*7 +: 7];
                k=k+1;
            end
        end
        size[i]=k;
        #1 clk=1; #1 clk=0;
        if(i>=2 && (packed_ids!==want[i-2] || count!==size[i-2][3:0]))
            $fatal(1,"gather %d",i);
    end
end
endmodule
"""


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('method,seed,cells,ram,mhz,vectors\n')
        for name in ('rank','rom'):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                (path/'map.hex').write_text(''.join(f'{encode(m):07x}\n' for m in range(256)))
                src=(ROOT.parent/'stage436'/f'{name}.v').read_text()+(ROOT/'gather.v').read_text()
                simulate(path,src,TB)
                route(path,path,name,'gather',[1024])
                f.write((path/f'rows_{name}.csv').read_text())
                f.flush()
