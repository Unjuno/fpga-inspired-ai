"""Align projection writes with suffix bound writes for one 48-bit RAM word."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage203'))
from reuse import shared,run
from collect_bank import report

MODES = ['high15','high15_packed']


def bundled(path,qa,mode):
    assert mode in MODES
    src = shared(path,qa,'compare')
    src = src.replace('stop_now = acc < bound;',
        'stop_now = $signed(acc[43:29]) < $signed(bound[43:29]);')
    if mode=='high15':
        return src
    edits = [
        ('reg signed [32:0] x [0:11];','reg [32:0] delay1, delay2;'),
        ('reg signed [43:0] thresholds [0:11];','(* ram_style="block" *) reg [47:0] pairs [0:11];'),
        ('if(load) x[slot] <= projection;', 'delay1 <= projection; delay2 <= delay1;'),
        ('thresholds[s2] <= updated;', 'pairs[s2] <= {delay2,updated[43:29]};'),
        ('p <= x[addr];\n  limit <= thresholds[addr];','{p,limit[43:29]} <= pairs[addr];\n  limit[28:0] <= 0;')]
    for old,new in edits:
        assert old in src
        src = src.replace(old,new)
    return src


if __name__=='__main__':
    if len(sys.argv)>1:
        run(ROOT,sys.argv[1],sys.argv[2],bundled)
    else:
        report(ROOT,MODES)
