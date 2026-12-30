"""Check linked queues against the shared RR model, then route."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage415'))
from banks415 import model,workloads,simulate,TB,route


def design(slots,extra):
    return (ROOT/'pool.v').read_text().replace('S=12',f'S={slots}').replace('EXTRA=0',f'EXTRA={extra}')


def shared(jobs,d):
    return model(jobs,d,shared=True)


def vectors(path,slots):
    cycles=full=simultaneous=0
    with (path/'vectors').open('w') as f:
        for _,jobs in workloads():
            lines,_=shared(jobs,slots//6)
            print(1,0,0,0,0,0,0,0,file=f)
            cycles+=1+len(lines)
            used=0
            for push,item,done,ready,chosen in lines:
                pop=chosen is not None
                if push and ready and pop:
                    simultaneous+=1
                    full+=int(used==slots)
                used+=push*ready-int(pop)
                assert 0<=used<=slots
                print(0,push,item,int(done is not None),jobs[done][0] if done is not None else 0,
                      ready,int(pop),chosen*8+jobs[chosen][0] if pop else 0,file=f)
            assert used==0
    return [cycles,full,simultaneous]


def measure(extra,dest):
    with (dest/'raw.csv').open('w') as f:
        f.write('slots,seed,cells,ram,mhz,cycles,full_exchange,simultaneous\n')
        for slots in (12,24):
            with tempfile.TemporaryDirectory() as tmp:
                path=Path(tmp)
                fields=vectors(path,slots)
                simulate(path,design(slots,extra),TB.replace('CYCLES',str(fields[0])))
                route(path,path,str(slots),'window',fields)
                f.write((path/f'rows_{slots}.csv').read_text())
                f.flush()


if __name__=='__main__':
    measure(0,ROOT)
