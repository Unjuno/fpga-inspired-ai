"""Move a fixed number of long reads between flows with matched randomness."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np
from statistics import median

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage519'))
from skew519 import delays, run as model, design as base
from rtl498 import T, Decoder, build, corpus, operands, frozen, memory, simulate, events, TB

POLICIES = ('strict','bypass','3','6')


def run(d,profile,seed,m,delay_override=None):
    if m.isdigit():
        return model(d,profile,seed,'bypass',delay_override,int(m))
    return model(d,profile,seed,m,delay_override)


def design(codes,d,m):
    if not m.isdigit():
        return base(codes,d,m)
    cap = int(m)
    src = base(codes,d,'bypass')
    # Biased count equals cap plus accepted reads on port zero minus port one.
    src = src.replace('wire [1:0] first,space;',f"""wire [1:0] first,space;
reg [{(2*cap).bit_length()-1}:0] balance;
wire [1:0] credit={{balance!=0,balance!={2*cap}}};""")
    src = src.replace('assign space[g]=','assign space[g]=credit[g] && ')
    src = src.replace('writing<=0; turn<=0;',f'balance<={cap}; writing<=0; turn<=0;')
    return src.replace('if(push) begin',"""if(push) begin
            balance<=flow ? balance-1'b1 : balance+1'b1;""")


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
        out.writerow('skew seed policy cycles last0 last1 gap0 gap1'.split())
        for skew in ('even','0','1'):
            for seed in range(83,99):
                delay = delays(seed,skew)
                for m in POLICIES:
                    trace,_ = run(16,'tail',seed,m,delay_override=delay)
                    src = design(codes,16,m)
                    times = [[t for t,r in enumerate(trace) if r[-1]>=0 and r[-1]//512==i]
                             for i in (0,1)]
                    assert all(len(v)==32 for v in times)
                    np.savetxt(path/'events.hex',list(events(trace)),fmt='%012x')
                    simulate(path,src,TB.replace('TICKS',str(len(trace))).replace('WIDTH','4'))
                    out.writerow([skew,seed,m,len(trace),*(v[-1]+1 for v in times),
                                  *(int(np.diff(v).max()) for v in times)])
                f.flush()
    with (ROOT/'raw.csv').open() as f:
        rows = list(csv.DictReader(f))
    for skew in ('even','0','1'):
        for m in POLICIES:
            g = [r for r in rows if r['skew']==skew and r['policy']==m]
            print(skew,m,*(median(int(r[k]) for r in g) for k in ('cycles','gap0','gap1')))


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
