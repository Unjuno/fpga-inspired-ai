from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage224'))
from aggregate_guard import report
report(ROOT,6)
