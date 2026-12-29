set -e
source env.sh
python router.py
sha256sum router.py profiles.json diagnose.py storage.py confirm.md confirm.json grid.py trial.py input_*34105.pt > locked.sha256
python pool.py confirm.json 0 1 2 3 4 5 6 7 8 > verify.log 2>&1
