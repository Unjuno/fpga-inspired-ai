"""Shorten tag ranking while preserving five clocks and newest-first ties."""
from pathlib import Path
import csv
import sys
from functools import partial
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage332'))
from route332 import frontier
from wires328 import build,cuts,verify,router

MODES = ('base','narrow','parallel','valid','compact')
HEADER = 'mode,route,cells,ram,MHz,beats,queries,cycles,wires,delay,routing,source,sink\n'


def timing(report):
    path, = [r['path'] for r in report['critical_paths'] if r['from']==r['to']]
    delay = sum(e['delay'] for e in path)
    routing = sum(e['delay'] for e in path if e['type']=='routing')
    return delay,routing,path[0]['from']['cell'],path[-1]['to']['cell']


def network(mode):
    # A newer slot always wins a tie. Occupied slots are a contiguous prefix.
    lines = []
    for i in range(4):
        for j in range(i+1,4):
            a,b = (f'rank_key[{k}][7:2]' for k in (i,j))
            if mode in ('valid','compact'):
                a,b = (f'lane[{k}].sum' for k in (i,j))
            lines.append(f'wire w{i}{j} = {a} <= {b};')
    for i in range(4):
        terms = [f'!w{j}{i}' for j in range(i)]
        if mode in ('valid','compact'):
            terms.append(f'occupied[{i}]')
        for j in range(i+1,4):
            terms.append(f'(w{i}{j} || !occupied[{j}])' if mode in ('valid','compact') else f'w{i}{j}')
        lines.append(f"wire win{i} = "+' && '.join(terms)+';')
    if mode=='compact':
        result = '(win0 ? lane[0].sum : lane[1].sum)'
        other = '(win2 ? lane[2].sum : lane[3].sum)'
        lines.append(f'wire [5:0] minimum = (win2 || win3) ? {other} : {result};')
    else:
        terms = [f'({{6{{win{i}}}}} & lane[{i}].sum)' for i in range(4)]
        lines.append('wire [5:0] minimum = '+' | '.join(terms)+';')
    lines.append("wire [8:0] result = {1'b0,minimum,win2|win3,win1|win3};")
    return '\n'.join(lines)+'\n'


def design(mode,levels):
    src = build('pairs',levels)
    if mode=='base':
        return src
    src = src.replace('reg [6:0] sum;', 'reg [5:0] sum;').replace('wire [8:0] rank_key','wire [7:0] rank_key')
    src = src.replace("9'h1ff","8'hff").replace('wire [8:0] a =','wire [7:0] a =').replace('wire [8:0] b =','wire [7:0] b =')
    if mode=='narrow':
        return src
    start = src.index('wire [7:0] a =')
    end = src.index('always @(posedge clk)',start)
    return (src[:start]+network(mode)+src[end:]).replace('a<b ? a : b','result')


def collect(root,modes,n):
    parts = [(root/f'rows_{m}.csv').read_text() for m in modes]
    assert all(len(p.splitlines())==n for p in parts)
    (root/'raw.csv').write_text(HEADER+''.join(parts))


if __name__=='__main__':
    if len(sys.argv)>1:
        mode = sys.argv[1]
        assert mode in MODES
        levels = cuts(int(frontier()['40']['mask'])).tolist()
        verify(ROOT,mode,levels,design(mode,levels),router=partial(router,extra=timing))
    else:
        collect(ROOT,MODES,3)
