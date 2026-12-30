"""Count selected register transitions, including the new sideband."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage475'))
from holdout475 import variants
from early473 import (T, Decoder, corpus, build, operands, frozen, fields, vectors,
                      simulate, TB, early, source)


def bench(mode,cycles):
    extra = {'ahead':'dut.mask','late':'dut.mask','decoded':'dut.decoded'}.get(mode,"32'b0")
    mac = ['dut.mac.xbus','dut.mac.wbus','dut.mac.pbus','sums','dut.mac.enables']
    mac += [f'dut.mac.lane[{i}].{v}' for i in range(4) for v in ('lo','hi')]
    sig = '{'+','.join(mac)+'}'
    return (TB.replace('CYCLES',str(cycles))
            .replace('integer i;', '''integer i,f,m=0,side=0,inputs=0;
reg [263:0] prev;
reg [31:0] ctrl;
reg [63:0] words_prev;''')
            .replace('        #1 clk=1;',f'''        prev={sig}; ctrl={extra}; words_prev={{dut.x,bus}};
        #1 clk=1;''')
            .replace('        if(result!==',f'''        prev=prev^{sig}; ctrl=ctrl^{extra}; words_prev=words_prev^{{dut.x,bus}};
        if ((^{{prev,ctrl,words_prev}})===1'bx) $fatal(1,"unknown");
        m=m+$countones(prev); side=side+$countones(ctrl); inputs=inputs+$countones(words_prev);
        if(result!==''')
            .replace('    end\nend\nendmodule','''    end
    f=$fopen("counts","w");
    $fdisplay(f,"%d %d %d",inputs,m,side);
    $fclose(f);
end
endmodule'''))


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('head mode beats input_link mac extra total'.split())
        for head in (116,117,118):
            dec = Decoder(api,head)
            order,codes = frozen(head,operands(dec,train,4))
            data = operands(dec,test,1,32)
            designs = [('split3',source(codes,3),5),('dense',early(codes,'dense'),5),
                       ('bus',early(codes,'bus'),5)]+variants(codes)
            for mode,src,latency in designs:
                cycles,sums = vectors(path,fields(data,order),False,latency)
                assert np.array_equal(sums.reshape(data[2].shape),data[2])
                simulate(path,src,bench(mode,cycles))
                counts = list(map(int,(path/'counts').read_text().split()))
                assert len(counts)==3
                out.writerow([head,mode,sums.size,*counts,sum(counts)])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
