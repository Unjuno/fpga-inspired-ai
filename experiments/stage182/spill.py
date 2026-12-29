"""Map the non-full last program page partly to logic for the largest head."""
from pathlib import Path
import csv
import json
import re
import sys
import tempfile
import subprocess
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage180'))
from stream import T,layout,features,inputs,program,score,rtl,verify,place


def split_rom(path,source,words,low):
    start = source.index('(* ram_style')
    end = source.index('reg [13:0] pc;')
    page = (len(words)//1024)*1024
    lines = [f'''(* ram_style="block" *) reg [11:0] main [0:{page-1}];
initial $readmemh("main.hex",main);''']
    (path/'main.hex').write_text(''.join(f'{v:x}\n' for v in words[:page]))
    parts = []
    for name,style,offset,width in [('hi','logic',low,12-low),('lo','block',0,low)]:
        if not width:
            continue
        vals = [(v>>offset)&((1<<width)-1) for v in words[page:]]
        (path/f'{name}.hex').write_text(''.join(f'{v:x}\n' for v in vals))
        lines.append(f'''(* ram_style="{style}" *) reg [{width-1}:0] {name} [0:{len(vals)-1}];
initial $readmemh("{name}.hex",{name});''')
        parts.append(f'{name}[pc[9:0]]')
    read = f"pc>={page} ? "+"{"+','.join(parts)+"} : main[pc]"
    return (source[:start]+'\n'.join(lines)+'\n'+source[end:]).replace('word_in <= mem[pc];',f'word_in <= {read};')


def main():
    _,_,test = features()
    x = T.cat([test[j][1][:1] for j in (0,1,6,15)])
    x = T.cat([x,T.zeros_like(x[:1])])
    _,ids,q,s,codes,inverse,_,_ = layout(118)
    words = program(codes,inverse)
    table,m,rounded,_ = inputs(x,q,s)
    source = rtl(m.flatten().tolist(),len(words))
    with tempfile.TemporaryDirectory() as tmp,(ROOT/'raw.csv').open('w') as f:
        path = Path(tmp)
        out = csv.writer(f,lineterminator='\n')
        out.writerow('tail_ram_bits route ram cells MHz'.split())
        for low in (12,8,0):
            text = source if low==12 else split_rom(path,source,words,low)
            (path/'design.v').write_text(text)
            verify(path,score(rounded,ids),table,words)
            script = 'read_verilog design.v; synth_ice40 -top top -json net.json'
            subprocess.run(['yowasp-yosys','-q','-p',script],cwd=path,check=True)
            args = ['yowasp-nextpnr-ice40','--hx8k','--package','ct256','--json','net.json',
                    '--pack-only','--pcf-allow-unconstrained']
            log = subprocess.run(args,cwd=path,capture_output=True,text=True,check=True)
            ram,available = map(int,re.search(r'ICESTORM_RAM:\s+(\d+)/\s*(\d+)',log.stderr+log.stdout).groups())
            if ram>available:
                (ROOT/'overflow.csv').write_text(f'tail_ram_bits,ram,available\n{low},{ram},{available}\n')
                continue
            for route in (1,2,3):
                cells,mhz = place(path,route)
                out.writerow([low,route,ram,cells,mhz])
                f.flush()


if __name__=='__main__':
    main()
