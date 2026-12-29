"""Compare explicit shared odd factors with ordinary signed digits."""
import csv
import json
from functools import lru_cache
from pathlib import Path
import subprocess
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage43'))
import synth


def shared(weights):
    lines = synth.rtl(weights,'csd').splitlines()[:2]
    factors = set()
    for i,w in enumerate(weights):
        shift = max(0,(abs(w)&-abs(w)).bit_length()-1)
        odd = abs(w)>>shift
        if odd not in factors:
            factors.add(odd)
            expr = "16'd0"
            for term in synth.digits.recode(odd,True):
                op = '+' if term>0 else '-'
                expr += f' {op} (z << {abs(term).bit_length()-1})'
            lines.append(f'wire [15:0] f{odd} = {expr};')
        sign = '-' if w<0 else ''
        lines.append(f'assign y[{16*i} +: 16] = {sign}(f{odd} << {shift});')
    return '\n'.join(lines+['endmodule'])


def depth(net):
    graph = {c['connections']['Y'][0]:c['connections']['A'] for c in net['cells'].values()}
    @lru_cache(None)
    def levels(n):
        return 0 if n not in graph else 1+max(map(levels,graph[n]))
    return max(map(levels,net['ports']['y']['bits']))


def main(inspect=None):
    jobs = []
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        script = []
        with (ROOT.parent/'stage43/raw.csv').open() as src:
            for row in csv.DictReader(src):
                if row['mode']!='csd':
                    continue
                weights = json.loads(row['weights'])
                for k in (4,6):
                    for mode in ('csd','shared'):
                        i = len(jobs)
                        jobs.append((row['matrix'],row['column'],k,mode,weights))
                        rtl = shared(weights) if mode=='shared' else synth.rtl(weights,mode)
                        (path/f'{i}.v').write_text(rtl)
                        script += ['design -reset',f'read_verilog {i}.v',
                                   'synth -top top -noabc',f'abc -lut {k}','clean',f'write_json {i}.json']
        (path/'map.ys').write_text('\n'.join(script)+'\n')
        subprocess.run(['yowasp-yosys','-q','-s','map.ys'],cwd=path,check=True)
        if inspect is not None:
            for i,job in enumerate(jobs):
                net = json.loads((path/f'{i}.json').read_text())['modules']['top']
                inspect(job, net)
            return
        with (ROOT/'raw.csv').open('w') as f:
            writer = csv.writer(f,lineterminator='\n')
            writer.writerow('matrix column k mode luts levels'.split())
            for i,job in enumerate(jobs):
                net = json.loads((path/f'{i}.json').read_text())['modules']['top']
                writer.writerow([*job[:-1],synth.check(net,job[-1]),depth(net)])


if __name__=='__main__':
    main()
