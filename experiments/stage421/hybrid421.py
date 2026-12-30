"""Expose the replacement-ready vector and verify the hybrid in Icarus."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage420'))
from hybrid420 import workloads,hybrid
from banks415 import src,TB,simulate,route


def design(extra):
    banks=src(1).replace('input [2:0] retired);','input [2:0] retired,output [5:0] available);')
    banks=banks.replace('assign ready=space[incoming];','assign ready=space[incoming];\nassign available=space;')
    return banks+(ROOT/'hybrid.v').read_text().replace('H=6',f'H={extra}')


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        f.write('slots,seed,cells,ram,mhz,cycles\n')
        for extra in (6,18):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                events=[]
                for key,jobs in workloads():
                    events.append([1]+[0]*7)
                    hybrid(jobs,1,extra,events)
                (path/'vectors').write_text(''.join(' '.join(map(str,r))+'\n' for r in events))
                simulate(path,design(extra),TB.replace('window dut','hybrid dut').replace('CYCLES',str(len(events))))
                route(path,path,str(extra+6),'hybrid',[len(events)])
                f.write((path/f'rows_{extra+6}.csv').read_text())
                f.flush()
