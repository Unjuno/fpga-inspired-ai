"""Replay the replicated Yosys netlists with iCE40 primitive models."""
from pathlib import Path
import csv
import json
import sys
import tempfile
import subprocess
import numpy as np
import yowasp_yosys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage464'))
from replicate464 import T, Decoder, build, corpus, operands, frozen, synth, run, replicate
from combined458 import pack, fields, encoded
from dot455 import TB

CELLS = Path(yowasp_yosys.__file__).parent/'share/ice40/cells_sim.v'


def simulate(path,design,n):
    # Yosys read_json requires distinct instance and wire names.
    cells = design["modules"]["head"]["cells"]
    for k in list(cells):
        if k.startswith("copy_"):
            cells[k+"_inst"] = cells.pop(k)
    (path/'variant.json').write_text(json.dumps(design))
    tb = TB.replace('N',str(n)).replace(
        'head dut(clk,reset,valid,first,last,din,bus,result,sums);',
        'head dut(.clk(clk),.reset(reset),.valid(valid),.first(first),.last(last),'
        '.din(din),.bus(bus),.result(result),.sums(sums));')
    # Synthesis absorbs decoded bits into LUTs. Check all observable outputs.
    tb = "\n".join(line for line in tb.splitlines() if "dut.dec" not in line)
    (path/'tb.v').write_text(tb)
    subprocess.run(['yowasp-yosys','-q','-p',
                    'read_json variant.json; write_verilog -noattr gates.v'],cwd=path,check=True)
    subprocess.run(['iverilog','-g2012','-DNO_ICE40_DEFAULT_ASSIGNMENTS','-s','tb',
                    '-o','sim',str(CELLS),'gates.v','tb.v'],cwd=path,check=True)
    subprocess.run(['vvp','sim'],cwd=path,check=True)
    return int((path/'counts').read_text())


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    api = build(path)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head mode beats lane_sums bus_changes'.split())
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            data = operands(dec,test,1,8)
            words = pack(fields(data,order))
            sums = ((data[2].reshape(-1,4)&32767)<<(15*np.arange(4))).sum(1)
            bus = encoded(data,order,codes)
            np.savetxt(path/'words.hex',words,fmt='%08x')
            np.savetxt(path/'codes.hex',bus,fmt='%08x')
            np.savetxt(path/'sums.hex',sums,fmt='%015x')
            synth(path,codes)
            design = json.loads((path/'net.json').read_text())
            _,placed = run((design,1,'base'))
            for mode in ('base','alternate','spatial','all'):
                net = design if mode=='base' else replicate(design,placed,mode)
                count = simulate(path,net,len(words))
                assert count==np.bitwise_count(bus ^ np.r_[0,bus[:-1]]).sum()
                out.writerow([head,mode,len(words),4*len(sums),count])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
