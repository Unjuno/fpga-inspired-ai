"""Compare bank-local updates against Stage 403 shared arithmetic."""
from pathlib import Path
import sys
import tempfile
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage403'))
from rtl403 import TB,simulate,route,vectors

if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)
        fields=vectors(path,6)
        src=(ROOT.parent/'stage403'/'history.v').read_text()+(ROOT/'local.v').read_text()
        simulate(path,src,TB.replace('history dut','local_history dut').replace('CYCLES',str(fields[1])))
        route(path,path,'local','local_history',fields)
        (ROOT/'raw.csv').write_text('method,seed,cells,ram,mhz,contexts,cycles,commits,live\n'+
                                    (path/'rows_local.csv').read_text())
