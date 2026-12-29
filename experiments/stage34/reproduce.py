"""Run from the unpacked experiment directory. Replays measurements into a NEW path."""
import pathlib,shutil,sys,subprocess,os,json
root=pathlib.Path(sys.argv[1]).resolve()
root.mkdir(parents=True,exist_ok=False)
for pattern in ['*.py','*.pt','coef.json','*.md','b?.log','expandB.log','confirm.json']:
 for f in pathlib.Path('.').glob(pattern):
  if not f.name.startswith('state_'):shutil.copy(f,root)
shutil.copytree('reproduction',root/'reproduction')
os.chdir(root)
for k in ['OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS']:os.environ[k]='1'
def run(*a):subprocess.run([sys.executable,*a],check=True)
def pool(name):run('pool.py',name,*map(str,range(9)))
jobs=json.load(open('confirm.json'))
json.dump([[k,s,m] for s in range(34101,34105) for k,_,m in jobs],open('initial.json','w'))
# Original extra timing repeats must not enter an independent refit.
for f in ['b2.log','b3.log','b4.log','expandB.log']:open(f,'w').close()
pool('initial.json')
run('router.py')
pool('confirm.json')
for f in ['audit','evaluate','checks','robustness']:run(f+'.py')
