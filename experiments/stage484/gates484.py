"""Exercise synchronous prefetch after mapping to actual iCE40 RAM cells."""
from pathlib import Path
import csv
import subprocess
import sys
import tempfile
import yowasp_yosys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage483'))
from bram483 import bram
from queue481 import T, Decoder, corpus, build, operands, frozen, prepare, TB, arrival

CELLS = Path(yowasp_yosys.__file__).parent/'share/ice40/cells_sim.v'


def gates(path,src,n,s,d,burst):
    tb = TB.replace('NWORDS',str(n)).replace('SLOTS',str(s)).replace('DEP',str(d)).replace('BURST',str(burst))
    tb = tb.replace('head dut(clk,reset,valid,first,last,din,ready,bus,result,sums);',
                    'head dut(.clk(clk),.reset(reset),.valid(valid),.first(first),.last(last),'
                    '.din(din),.ready(ready),.bus(bus),.result(result),.sums(sums));')
    tb = '\n'.join(line for line in tb.splitlines() if 'dut.count' not in line)
    (path/'tb.v').write_text(tb)
    (path/'design.v').write_text(src)
    subprocess.run(['yowasp-yosys','-q','-p',
                    'read_verilog design.v; synth_ice40 -top head; write_verilog -noattr gates.v'],
                   cwd=path,check=True)
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                    '-o','sim',str(CELLS),'gates.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)
    actual = list(map(int,(path/'counts').read_text().split()))
    schedule,stalls,peak = arrival(s,d,burst,n)
    assert actual==[peak,stalls,len(schedule)+4+s] and stalls>0
    return actual


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    order,codes = frozen(116,operands(dec,train,4))
    n = prepare(path,operands(dec,test,1,2),order,codes)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode depth beats burst peak stalls cycles'.split())
        for s,d in ((2,4),(4,6)):
            for kind in ('stored','implicit'):
                stats = gates(path,bram(codes,s,d,kind),n,s,d,16)
                out.writerow([f'{kind}{4//s}',d,n,16,*stats])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
