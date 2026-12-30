"""Check the actual primitive mapping under bursty late returns."""
from pathlib import Path
import sys
import csv
import tempfile
import subprocess
import numpy as np
import yowasp_yosys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage501'))
from tags501 import (T, Decoder, build, corpus, operands, frozen, memory, model, design,
                     compact, events, TB, DEPTHS)

CELLS = Path(yowasp_yosys.__file__).parent/'share/ice40/cells_sim.v'


def simulate(path,src,d,trace):
    np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
    tb = TB.replace('TICKS',str(len(trace))).replace('WIDTH',str((d-1).bit_length()))
    start = tb.index('windowed dut')
    end = tb.index('integer i,done')
    tb = tb[:start]+"""windowed dut(.clk(clk),.reset(reset),.req(req),.id0({1'b0,a}),.id1({1'b1,b}),
        .grant(grant),.request(request),.accept(accept),.address(address),.ticket(ticket),
        .response(response),.returned(returned[WIDTH-1:0]),.din(mem[source]),
        .result(result),.tag(tag),.sums(sums));
""".replace('WIDTH',str((d-1).bit_length()))+tb[end:]
    (path/'tb.v').write_text(tb.replace(' || dut.pop!==pop',''))
    (path/'design.v').write_text(src)
    subprocess.run(['yowasp-yosys','-q','-p',
                    'read_verilog design.v; synth_ice40 -top windowed; write_verilog -noattr gates.v'],
                   cwd=path,check=True)
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                    '-o','sim',str(CELLS),'gates.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)
    return (path/'gates.v').read_text().count('SB_RAM40_4K ')


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(build(path),116)
    order,codes = frozen(116,operands(dec,train,4))
    memory(path,dec,order,test)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('depth mode cycles overtakes ram'.split())
        for d in DEPTHS:
            trace,stats = model(d,'tail',41,policy='due',period=4)
            for name,builder in [('full',design),('compact',compact)]:
                ram = simulate(path,builder(codes,d),d,trace)
                out.writerow([d,name,stats[0],stats[2],ram])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
