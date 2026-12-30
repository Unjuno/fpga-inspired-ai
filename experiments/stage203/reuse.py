"""Reuse the registered lane multiplier while loading the bound table."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage202'))
from resident import build,run


def shared(path,qa,mode):
    assert mode=='compare'
    src = build(path,qa,mode)
    assert src.count('term <= x*weight;')==1
    src = src.replace('output reg done, rejected,','output signed [40:0] tap, output reg done, rejected,')
    src = src.replace('reg signed [40:0] term;', 'reg signed [40:0] term;\nassign tap = term;')
    src = src.replace('reg signed [40:0] product;', 'wire signed [40:0] product;')
    for line in ['reg signed [32:0] pin;', 'reg signed [7:0] factor;', '  pin <= projection;',
                 '  factor <= extreme;', '  product <= pin*factor;']:
        assert line in src
        src = src.replace(line+'\n','')
    return src.replace('gap,p,weight,limit,done','gap,load ? projection : p,load ? extreme : weight,limit,product,done')


if __name__=='__main__':
    run(ROOT,sys.argv[1],'compare',shared)
