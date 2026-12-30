from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage210'))
from pool import pool
pool(ROOT,['method','policy','ratio'],12)
