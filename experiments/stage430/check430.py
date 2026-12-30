"""Verify exclusive ownership, including returned and never-used slots."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
for n in (424,428,431):
    sys.path.insert(0,str(ROOT.parent/f'stage{n}'))
from stress424 import MONITOR,stress,TB,simulate
from free428 import design
from bypass431 import design as bitmap

FREE=MONITOR.split('    if((~seen)')[0]+"""
    if(total!==dut.used || total>dut.virgin || dut.virgin>NODES || (^dut.virgin)===1'bx)
        $fatal(1,"occupancy %d",i);
    ptr=dut.first;
    for(hops=total;hops<dut.virgin;hops=hops+1) begin
        if((^ptr)===1'bx || ptr>=dut.virgin || seen[ptr]) $fatal(1,"free chain %d",i);
        seen[ptr]=1;
        ptr=dut.link[ptr];
    end
    for(k=0;k<NODES;k=k+1)
        if(seen[k] !== (k<dut.virgin)) $fatal(1,"partition %d",i);
end
endtask
"""


def resets(lines):
    # Truncate each frame before drain. Reset cancels pending completions.
    frames=[]
    for line in lines:
        if line[0]:
            frames.append([])
        frames[-1].append(line)
    partial=[]
    for n in (3,17,129,1024,1900):
        for frame in frames:
            partial.extend(frame[:n])
    return partial+lines


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('slots mode seed cycles resets admissions full_exchange singleton_replace'.split())
        for slots in (12,24):
            for seed in (424,425,426):
                lines,stats=stress(slots,seed)
                events=resets(lines)
                for mode,src,monitor in [('eager',design(slots,0),FREE),('lazy',design(slots,1),FREE),
                                         ('bitmap',bitmap(slots),MONITOR)]:
                    with tempfile.TemporaryDirectory() as tmp:
                        path=Path(tmp)
                        (path/'vectors').write_text(''.join(' '.join(map(str,x))+'\n' for x in events))
                        tb=TB.replace('initial begin',monitor+'initial begin').replace('CYCLES',str(len(events)))
                        tb=tb.replace('NODES',str(slots)).replace('LIMIT',str(slots))
                        tb=tb.replace('if(r!=8','if(!reset) check_pool;\n        if(r!=8')
                        simulate(path,src,tb)
                        w.writerow([slots,mode,seed,len(events),sum(x[0] for x in events),
                                    sum(x[1]*x[5] for x in events),stats[2],stats[3]])
                        f.flush()
