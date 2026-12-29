"""ASAP vs ALAP pipeline cuts with shared delay lines."""
import csv
import sys
from functools import lru_cache
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage44'))
import fabric


def plans(net, limit):
    graph = {c['connections']['Y'][0]:c['connections']['A'] for c in net['cells'].values()}
    inputs = set(net['ports']['x']['bits'])
    outputs = set(net['ports']['y']['bits'])-{'0','1'}
    consumers = {n:set() for n in inputs.union(graph)}
    for n,args in graph.items():
        for a in args:
            if a in consumers:
                consumers[a].add(n)

    @lru_cache(None)
    def level(n):
        return 1+max(map(level, graph[n])) if n in graph else 0

    @lru_cache(None)
    def tail(n):
        return 1+max(map(tail,consumers[n]),default=0)

    stages = (max(map(level,outputs))+limit-1)//limit
    for policy in ('early','late'):
        place = {i:0 for i in inputs}
        for n in graph:
            place[n] = ((level(n)-1)//limit if policy=='early'
                        else stages-1-(tail(n)-1)//limit)
        depth = {}
        for n in sorted(graph,key=level):
            assert 0<=place[n]<stages
            depth[n] = 1+max((depth[a] for a in graph[n]
                              if a in graph and place[a]==place[n]),default=0)
        assert max(depth.values())<=limit
        registers = unshared = 0
        for n,targets in consumers.items():
            gaps = [place[t]-place[n] for t in targets]
            if n in outputs:
                gaps.append(stages-1-place[n])
            assert all(g>=0 for g in gaps)
            registers += max(gaps,default=0)
            unshared += sum(gaps)
        yield policy,stages,registers,unshared


def main():
    with (ROOT/'raw.csv').open('w') as f:
        writer = csv.writer(f,lineterminator='\n')
        writer.writerow('matrix column k mode limit policy stages registers unshared'.split())
        def inspect(job,net):
            fabric.synth.check(net,job[-1])
            for limit in (1,2,3,4,6):
                for plan in plans(net,limit):
                    writer.writerow([*job[:-1],limit,*plan])
        fabric.main(inspect)


if __name__=='__main__':
    main()
