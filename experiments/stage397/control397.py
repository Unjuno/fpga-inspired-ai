"""Calibrate a small dispatch table then test it on disjoint prompt blocks."""
import csv
from pathlib import Path
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter_ns,process_time_ns
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage393'))
from stream393 import T,Decoder,build,corpus,stream,cases,differences

ACTIONS={'bulk':(1,16,'bulk'),'q2':(2,8,'queue'),'s2':(2,16,'stripe'),
         'q4':(4,8,'queue'),'s4':(4,16,'stripe')}
# A terminal ID can shorten generation. Other features are declared limits.
def bucket(caps,stop):
    limits=caps.tolist()
    if stop>=0:
        return 'stop'
    if sum(limits)<=64*8:
        return 'light'
    return 'wide' if max(limits)-min(limits)>=12 else 'heavy'


def fit(rows):
    groups={}
    for r in rows:
        groups.setdefault((r['block'],r['profile'],r['rep']),{})[r['action']]=r
    def winner(samples):
        return min(ACTIONS,key=lambda a:median(int(g[a]['ns'])/int(g['bulk']['ns']) for g in samples))
    table={'global':winner(list(groups.values()))}
    for b in ('stop','light','wide','heavy'):
        table[b]=winner([g for g in groups.values() if g['bulk']['bucket']==b])
    return table


def workloads(block,test):
    yield from cases(block)
    if test:
        for name,limits,stop in [('medium',[16]*64,-1),('split',[4,28]*32,-1),
                                 ('rare',[32]*64,10)]:
            yield name,T.tensor(limits,dtype=T.int32),stop


@T.inference_mode()
def measure(api,executor,test):
    assert T.get_num_threads()==1
    decoder=Decoder(api,117 if test else 116)
    _,rows=corpus(ROOT.parent/('stage364' if test else 'stage352'))
    table={}
    if test:
        with (ROOT/'raw.csv').open() as src:
            table=fit(csv.DictReader(src))
        print(table,flush=True)
    stage=398 if test else 397
    actions=list(ACTIONS)+(['adaptive'] if test else [])
    with (ROOT.parent/f'stage{stage}'/'raw.csv').open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow('block profile bucket rep action selected flips words ticks first_ns ns cpu_ns'.split())
        for block in range(3):
            batch=rows[64*block:64*block+64]
            for name,caps,stop in workloads(block,test):
                b=bucket(caps,stop)
                checks={}
                for rep in range(-1,len(actions)):
                    k=max(rep,0)
                    for action in actions[k:]+actions[:k]:
                        cpu=process_time_ns()
                        start=perf_counter_ns()
                        selected=table[bucket(caps,stop)] if action=='adaptive' else action
                        workers,width,policy=ACTIONS[selected]
                        launch=perf_counter_ns()-start
                        out,trace,stats=stream(executor,decoder,batch,caps,stop,width,policy,
                                                rep<0,workers=max(workers,2))
                        elapsed=perf_counter_ns()-start
                        cost=process_time_ns()-cpu
                        if rep<0:
                            if action=='bulk':
                                ref,baseline=out,trace
                            checks[action]=differences(trace,baseline)
                        else:
                            w.writerow([block,name,b,rep,action,selected,int((out!=ref).sum()),checks[action],
                                        stats[0],launch+stats[1],elapsed,cost])
                f.flush()


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp, ThreadPoolExecutor(3) as executor:
        api=build(tmp)
        measure(api,executor,False)
        measure(api,executor,True)
