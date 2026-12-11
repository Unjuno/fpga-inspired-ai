import json, hashlib
from pathlib import Path
root = Path(__file__).resolve().parent
items = json.loads((root/'archive_manifest.json').read_text())
for stage in items:
    for file in stage['files']:
        p = root/file['path']
        assert p.stat().st_size == file['bytes'], p
        assert hashlib.sha256(p.read_bytes()).hexdigest() == file['sha256'], p
print('Verified', sum(len(s['files']) for s in items), 'files across', len(items), 'stages')
