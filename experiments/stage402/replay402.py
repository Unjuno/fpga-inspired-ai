"""Replay only selected fixed-arm measurements with independent state per path."""
import csv
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage401'))
from online401 import ARMS,POLICIES,Controller


def load():
    groups={}
    with (ROOT.parent/'stage401'/'raw.csv').open() as f:
        for r in csv.DictReader(f):
            groups.setdefault(tuple(int(r[k]) for k in ('path','phase','step')),{})[r['policy']]=r
    assert len(groups)==192 and all(len(g)==6 for g in groups.values())
    return groups


def live(groups):
    for cores in (0,1,2,4):
        subset=[g for g in groups.values() if not cores or int(g['bulk']['cores'])==cores]
        for p in POLICIES:
            total=sum(int(g[p]['ns']) for g in subset)
            base=sum(int(g['capacity']['ns']) for g in subset)
            print(cores,p,round(total/base,4),sum(int(g[p]['probe']) for g in subset),
                  [sum(g[p]['arm']==a for g in subset) for a in ARMS])


def main(groups):
    with (ROOT/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('path context period shift probes switches bulk s2 s4 ns cpu_ns capacity_ns probe_excess_ns'.split())
        for path in (0,1):
            for context in ('none','cap','cores','both'):
                for period in (4,8,16,32,128):
                    for shift in (0,1,2,3):
                        ctrl=Controller(period,shift)
                        probes=switches=ns=cpu=base=excess=0
                        prev=None
                        counts=dict.fromkeys(ARMS,0)
                        for (i,phase,step),g in sorted(groups.items()):
                            if path!=i:
                                continue
                            meta=g['bulk']
                            key=(meta['cores'] if context in ('cores','both') else 0,
                                 meta['cap'] if context in ('cap','both') else 0)
                            arm,probe=ctrl.choose(key)
                            obs=g[arm]
                            ctrl.update(key,arm,int(obs['feedback_us']))
                            counts[arm]+=1
                            probes+=probe
                            switches+=prev is not None and prev!=arm
                            prev=arm
                            ns+=int(obs['ns'])
                            cpu+=int(obs['cpu_ns'])
                            base+=int(g[g['capacity']['arm']]['ns'])
                            if probe:
                                excess+=int(obs['ns'])-min(int(g[a]['ns']) for a in ARMS)
                        w.writerow([path,context,period,shift,probes,switches,*counts.values(),ns,cpu,base,excess])


if __name__=='__main__':
    groups=load()
    live(groups)
    main(groups)
