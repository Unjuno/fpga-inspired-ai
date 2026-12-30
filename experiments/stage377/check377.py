"""Check physical bank/row storage and page recycling with live token tags."""
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage375'))
from banks375 import traces,replay,addresses


def verify(lens,page,budget,banks,layout):
    memory={}
    owners={}
    checks=writes=errors=0
    def visit(running):
        nonlocal checks,writes,errors
        streams=addresses(running,page,banks,layout)
        for (lane,n,frames),stream in zip(running,streams):
            if n==1:
                owners[lane]=writes
            address=frames[-1]*page+(n-1)%page
            memory[address//banks,stream[-1]]=(owners[lane],n-1)
            writes+=1
        for (lane,n,frames),stream in zip(running,streams):
            for k,bank in enumerate(stream):
                address=frames[k//page]*page+k%page
                errors+=memory.get((address//banks,bank))!=(owners[lane],k)
                checks+=1
    replay(lens,page,budget,'grow',visit)
    return writes,checks,errors


if __name__=='__main__':
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('stage profile block page budget banks layout writes checks errors'.split())
        for key,lens,_ in traces():
            for page in (4,8,16):
                for budget in (128,256):
                    for banks in (4,8):
                        for layout in ('linear','xor','lane'):
                            w.writerow([*key,page,budget,banks,layout,*verify(lens,page,budget,banks,layout)])
