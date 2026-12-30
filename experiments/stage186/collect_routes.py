from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage185'))
from collect import collect

collect(ROOT,[128,256,512],'seed,budget,vectors,cycles,route,ram,cells,MHz',3)
