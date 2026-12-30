"""Count all three activity components directly in integrated RTL."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
for n in (455,458):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from combined458 import T, Decoder, build, corpus, operands, fields, pack, WIDTHS, table, encoded
from dot455 import TB, circuit, simulate

MAC = '{dut.mac.xbus,dut.mac.wbus,dut.mac.pbus,sums,dut.mac.enables}'
BENCH = (TB.replace('integer i,f,changes=0;', '''integer i,f,changes=0,raw=0,mac=0;
reg [31:0] xprev;
reg [175:0] mprev;''')
         .replace('prev=bus;',f'prev=bus; xprev=dut.x; mprev={MAC};')
         .replace('prev=prev^bus;',f'''prev=prev^bus;
        xprev=xprev^dut.x; mprev=mprev^{MAC};
        if ((^mprev)===1'bx || (^xprev)===1'bx) $fatal(1,"unknown state");
        raw=raw+$countones(xprev);
        mac=mac+$countones(mprev);''')
         .replace('"%d",changes','"%d %d %d",raw,changes,mac'))


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    api = build(path)
    with (ROOT.parent/'stage458/raw.csv').open() as f:
        rows = [r for r in csv.DictReader(f) if r['mode']=='full' and r['gating']=='both']
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed block start beats input_bits link_bits mac_bits total'.split())
        for seed in (116,117,118):
            dec = Decoder(api,seed)
            cal = operands(dec,train,4)
            tests = {b:operands(dec,test,b) for b in (0,2)}
            for r in rows:
                if int(r['seed'])!=seed:
                    continue
                order = np.array(list(r['schedule']),dtype=int).reshape(24,4)
                codes = [table(w,'full',x) for w,x in zip(WIDTHS,fields(cal,order))]
                data = tests[int(r['block'])]
                words = pack(fields(data,order))
                sums = ((data[2].reshape(-1,4)&32767)<<(15*np.arange(4))).sum(1)
                np.savetxt(path/'words.hex',words,fmt='%08x')
                np.savetxt(path/'codes.hex',encoded(data,order,codes),fmt='%08x')
                np.savetxt(path/'sums.hex',sums,fmt='%015x')
                simulate(path,circuit(codes,'both'),BENCH.replace('N',str(len(words))))
                counts = list(map(int,(path/'counts').read_text().split()))
                assert counts==[int(r[k]) for k in ('input_bits','link_bits','mac_bits')]
                out.writerow([seed,r['block'],r['start'],len(words),*counts,sum(counts)])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
