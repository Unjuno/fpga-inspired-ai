"""Route three sizes of frequency-prioritized prefix dictionary."""
from pathlib import Path
import csv
import sys
import tempfile
import json
import subprocess
import numpy as np
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage184'))
from integrated import T,features,program,inputs,connected,verify,score,place
from split import unique,packed
from generalize import decode


def read(seed,budget,policy,stage=185):
    buf = (ROOT.parent/f'stage{stage}/{seed}_{budget}_{policy}.bin').read_bytes()
    assert len(buf)==27648
    c = T.from_numpy(np.frombuffer(buf[:6144],dtype='<f4').copy()).reshape(24,16,4)
    x = T.arange(2048)
    ids = T.cat([decode(buf[6144:],4).reshape(21,2048),T.stack([x&15,(x>>4)&15,x>>8])])
    return c,ids


def main(budget):
    _,_,test = features()
    x = T.cat([doc[1][:1] for doc in test]+[T.zeros(1,96),T.ones(1,96),-T.ones(1,96)])
    c,ids = read(117,budget,'hot')
    _,q,s = packed(c,ids)
    codes,inverse,*_ = unique(ids[:21])
    words = program(codes,inverse)
    _,m,rounded,_ = inputs(x,q,s)
    with tempfile.TemporaryDirectory() as tmp,(ROOT/f'rows{budget}.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        (path/'design.v').write_text(connected(path,q,m,words))
        verify(path,x,score(rounded,ids),words)
        script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
        subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
        for route in (1,2,3):
            cells,mhz = place(path,route)
            ram = json.loads((path/'report.json').read_text())['utilization']['ICESTORM_RAM']['used']
            out.writerow([117,budget,len(x),392+len(words),route,ram,cells,mhz])
            f.flush()


if __name__=='__main__':
    main(int(sys.argv[1]))
