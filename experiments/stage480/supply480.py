"""Feed the folded RTL from a paced source with a bounded ingress queue."""
from pathlib import Path
import csv
import sys
import tempfile
import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage477'))
from fold477 import T, Decoder, build, corpus, operands, frozen, variants, verify, TB


def arrival(slots,depth,burst,n):
    sent = consumed = tick = free = stalls = peak = 0
    schedule = []
    # One word per clock for burst clocks, then wait until next 4*burst period.
    # A blocked producer freezes its own phase. An empty queue can bypass.
    phase = 0
    while consumed<n:
        if phase<burst and sent<n:
            if sent-consumed==depth and tick<free:
                stalls += 1
            else:
                sent += 1
                phase += 1
        else:
            phase = (phase+1)%(burst*4)
        schedule.append(int(sent>consumed))
        if sent>consumed and tick>=free:
            free = tick+slots
            consumed += 1
        peak = max(peak,sent-consumed)
        assert peak<=depth
        tick += 1
    return schedule,stalls,peak


def bench(path,schedule,latency):
    cycles = len(schedule)+latency
    np.savetxt(path/'offer.hex',schedule+[0]*latency,fmt='%x')
    return (TB.replace('integer pause_until',f'reg offer[0:{cycles-1}]; integer pause_until')
            .replace('    $readmemh("words.hex"', '    $readmemh("offer.hex",offer);\n    $readmemh("words.hex"')
            .replace('j<BEATS && i>=pause_until','offer[i]'))


@T.inference_mode()
def main(path):
    assert T.get_num_threads()==1
    api = build(path)
    _,train = corpus(ROOT.parent/'stage352')
    _,test = corpus(ROOT.parent/'stage364')
    dec = Decoder(api,116)
    order,codes = frozen(116,operands(dec,train,4))
    data = operands(dec,test,1,8)
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('mode burst depth peak stalls cycles'.split())
        for mode,src,latency in variants(codes):
            slots = 4//int(mode[-1])
            for burst,depth in [(1,1),(8,1),(8,4),(8,6),(8,8)]:
                schedule,stalls,peak = arrival(slots,depth,burst,3072)
                cycles = verify(path,src,data,order,codes,slots,latency,0,bench(path,schedule,latency))
                assert cycles==len(schedule)+latency
                out.writerow([mode,burst,depth,peak,stalls,cycles])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        main(Path(tmp))
