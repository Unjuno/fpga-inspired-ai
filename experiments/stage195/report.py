from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage192'))
from summarize import summarize
summarize(ROOT,['precision','rank'],1056)
