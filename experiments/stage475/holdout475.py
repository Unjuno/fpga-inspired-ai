"""Compare earlier gating with registered decode on additional placements."""
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage473'))
from early473 import T, experiment, early, registered


def variants(codes):
    ahead = early(codes,'ahead')
    # Let identical activation registers merge. Still hold inactive partial products.
    late = ahead.replace('if(valid && take) begin a<=x; b<=w; end',
                         'if(valid) begin a<=x; b<=w; end')
    assert late!=ahead
    return [('decoded',registered(codes),6),('ahead',ahead,5),('late',late,5)]


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp,T.inference_mode():
        experiment(Path(tmp),ROOT,variants,(7,8,9))
