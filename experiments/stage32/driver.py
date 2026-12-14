import json,sys,subprocess,pathlib,time
R=pathlib.Path(__file__).resolve().parent
p=sys.argv[1];start=time.perf_counter_ns();order=json.loads((R/'order32.json').read_text())[p];limit=int(sys.argv[2]);completed=0
if p=='test': assert (R/'selection32.json').exists()
for i,(k,s,m) in enumerate(order):
 name=f'{k}_{s}_{m}';out=R/f'run_{name}.json';status=R/f'exit_{name}'
 if out.exists() and status.exists() and status.read_text().strip()=='0':continue
 with (R/f'log_{name}.txt').open('w') as f:r=subprocess.run(['taskset','-c','0',sys.executable,str(R/'bench.py'),k,str(s),m],stdout=f,stderr=subprocess.STDOUT,cwd=R)
 status.write_text(str(r.returncode)+'\n');print(f'{p} {i+1}/{len(order)} {name} exit {r.returncode} '+(R/f'log_{name}.txt').read_text().splitlines()[-1],flush=True)
 if r.returncode:sys.exit(r.returncode)
 completed+=1
 if completed>=limit:break
with (R/f'{p}_wall_parts_ns.txt').open('a') as f:f.write(str(time.perf_counter_ns()-start)+'\n')
