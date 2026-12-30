"""Cycle-accurate control simulation followed by three routes per policy."""
from pathlib import Path
import random
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage206'))
from projection import simulate,route

MODES = ('fixed4','fixed8','ready4','ready8','wait8')


def vectors(mode):
    rng = random.Random(367)
    queue = []
    held = None
    records = []
    sent = retired = stalls = blocked = groups = partial = 0
    arrivals = 0
    for t in range(4096):
        if t<4000:
            arrivals += rng.random() < (0.95 if t%256<160 else 0.2)
        push = int(sent<arrivals)
        ready = len(queue)<16
        flush = int(t>=4000 and sent==arrivals)
        expired = int(bool(queue) and t-queue[0][1]>=5)
        accept = int(t>=4000 or (t%128>=48 and rng.random()<0.55))
        cap = int(mode[-1])
        grant = held
        if not grant and queue:
            n = len(queue)
            if mode.startswith('fixed'):
                if n>=cap or flush:
                    grant = cap,min(n,cap)
            elif mode!='wait8' or n>=cap or expired or flush:
                w = min(cap,1<<(n.bit_length()-1))
                grant = w,w
        w,u = grant or (0,0)
        fields = [(push,1),(flush,1),(expired,1),(accept,1),(ready,1),(bool(grant),1),
                  (w,4),(u,4),(retired%16,4),(sent%16,4),(len(queue),5)]
        value = 0
        for item,bits in fields:
            value = (value<<bits)|item
        records.append(value)
        held = None
        if grant and accept:
            assert [i for i,_ in queue[:u]]==list(range(retired,retired+u))
            del queue[:u]
            retired += u
            groups += 1
            partial += u<w
        elif grant:
            held = grant
            stalls += 1
        if push and ready:
            queue.append((sent,t))
            sent += 1
        blocked += push and not ready
    assert sent==retired==arrivals and not queue and stalls and blocked
    return records,[sent,retired,groups,stalls,blocked,partial]


TB = """module tb;
reg clk=0,reset=1,push=0,flush=0,expired=0,accept=0;
wire ready,valid; wire [3:0] width,used,head,tail; wire [4:0] count;
reg er,ev; reg [3:0] ew,eu,eh,et; reg [4:0] ec;
reg [26:0] vectors[0:4095]; integer i;
top dut(clk,reset,push,flush,expired,accept,ready,valid,width,used,head,tail,count);
task tick; begin #1 clk=1; #1 clk=0; end endtask
initial begin
  $readmemh("vectors",vectors); tick; reset=0;
  for(i=0;i<4096;i=i+1) begin
    {push,flush,expired,accept,er,ev,ew,eu,eh,et,ec}=vectors[i]; #1;
    if({ready,valid,head,tail,count}!=={er,ev,eh,et,ec} ||
       (valid && {width,used}!=={ew,eu})) $fatal(1,"mismatch %d",i);
    tick;
  end
  if(count!==0) $fatal(1,"not empty");
end
endmodule"""


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        src = (ROOT/'grant.v').read_text().replace('POLICY=0',f'POLICY={MODES.index(mode)}')
        records,stats = vectors(mode)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            (path/'vectors').write_text(''.join(f'{v:x}\n' for v in records))
            simulate(path,src,TB)
            route(path,ROOT,mode,'top',stats)
    else:
        parts = [(ROOT/f'rows_{m}.csv').read_text() for m in MODES]
        assert all(len(p.splitlines())==3 for p in parts)
        (ROOT/'raw.csv').write_text('mode,route,cells,ram,MHz,sent,retired,groups,stalls,blocked,partial\n'+''.join(parts))
