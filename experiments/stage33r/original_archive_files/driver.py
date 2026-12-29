import pathlib,sys,json,subprocess,time,os
R=pathlib.Path(__file__).resolve().parent
part=sys.argv[1];limit=int(sys.argv[2]) if len(sys.argv)>2 else 10**9;completed=0;order=json.loads((R/'order.json').read_text())[part];t=time.perf_counter()
for k,seed,mode in order:
 p=R/f'run_{k}_{seed}_{mode}.json';ex=R/f'exit_{k}_{seed}_{mode}';log=R/f'log_{k}_{seed}_{mode}.txt'
 if p.exists() and ex.exists() and ex.read_text().strip()=='0':continue
 start=time.perf_counter()
 with log.open('w') as f: r=subprocess.run(['taskset','-c','0',sys.executable,str(R/'bench.py'),k,str(seed),mode],stdout=f,stderr=subprocess.STDOUT)
 ex.write_text(str(r.returncode)+'\n');print(k,seed,mode,r.returncode,round(time.perf_counter()-start,3),flush=True)
 with (R/'wall.jsonl').open('a') as f:f.write(json.dumps(dict(k=k,seed=seed,mode=mode,status=r.returncode,seconds=time.perf_counter()-start))+'\n')
 if r.returncode: raise SystemExit(r.returncode)
 completed+=1
 if completed>=limit:break
print(part,'chunk complete',round(time.perf_counter()-t,3),flush=True)
