import zipfile,pathlib,hashlib
P=pathlib.Path
files=set()
for pat in ['*.py','*.md','*.json','input*.pt','test.pt','*.sha256','reproduction/**/*','b?.log','expandB.log','env.sh','states.log','validate.sh','original/*']:
 files.update(f for f in P().glob(pat) if f.is_file() and '__pycache__' not in str(f))
files-={P(f) for f in ['expand.py','watch.py','status.py','states.py']}
with zipfile.ZipFile('/mnt/data/stage34_verified.zip','w',zipfile.ZIP_DEFLATED) as z:
 for f in sorted(files):z.write(f)
 z.writestr('SHA256SUMS',''.join(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f)+'\n' for f in sorted(files)))
with zipfile.ZipFile('/mnt/data/stage34_verified.zip') as z:
 assert z.testzip()==None
 assert len([n for n in z.namelist() if n.startswith('run_')])==1155
 print(len(z.namelist()))
