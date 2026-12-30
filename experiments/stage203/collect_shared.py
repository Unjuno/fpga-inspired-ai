from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage202'))
from collect_bank import report

report(ROOT,['compare'])
