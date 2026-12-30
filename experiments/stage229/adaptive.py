"""Two-bit confidence with separate prefill and generation feedback policies."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage224'))
from guard import T,Cache,scorer,metrics,corpus


def update(count,correct):
    return min(3,count+1) if correct else max(0,count-1)


class Predictor(Cache):
    def __init__(self,prompt,local,feedback):
        super().__init__([])
        self.local = local
        self.feedback = feedback
        self.counts = {}
        for token in prompt[1:]:
            self.observe(token,token,False)

    def read(self):
        for key,entries in self.slots():
            if key in entries:
                return key,entries[key]
        return (),-1

    def choose(self):
        key,alt = self.read()
        count = self.counts.get(key if self.local else (),1)
        return alt,alt>=0 and count>=2

    def observe(self,token,base,generated):
        key,alt = self.read()
        if alt>=0 and (not generated or self.feedback!='freeze'):
            slot = key if self.local else ()
            observed = base if generated and self.feedback=='shadow' else token
            self.counts[slot] = update(self.counts.get(slot,1),alt==observed)
        # Local confidence belongs to the current resident tag only.
        if self.local:
            for key,entries in self.slots():
                if key not in entries and len(entries)==2:
                    self.counts.pop(next(iter(entries)),None)
        self.push(token)


MODES = ['global_freeze','global_self','global_shadow','local_freeze','local_self','local_shadow']


@T.no_grad()
def evaluate(seed,root,modes,factory,*,rank=None,dataset=corpus):
    names,truth = dataset()
    logits = scorer(seed)
    with (root/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for offset in range(0,len(names),32):
            batch = truth[offset:offset+32]
            jobs = [(i,mode,factory(row,mode),[],[0,0,0])
                    for i,row in enumerate(batch[:,:64].tolist()) for mode in modes]
            for step in range(32):
                # Different policies often share an identical history.
                keys = [(i,tuple(seq)) for i,_,_,seq,_ in jobs]
                unique = list(dict.fromkeys(keys))
                inputs = T.tensor([batch[i,:64].tolist()+list(seq) for i,seq in unique])
                scores = T.cat([logits(x) for x in inputs.split(64)])
                predictions = scores.argmax(1)
                if rank:
                    by_key = dict(zip(unique,scores))
                base = dict(zip(unique,predictions.tolist()))
                for key,(_,_,state,seq,counts) in zip(keys,jobs):
                    alt,take = rank(state,by_key[key]) if rank else state.choose()
                    token = alt if take else base[key]
                    counts[0] += alt>=0
                    counts[1] += take
                    counts[2] += token!=base[key]
                    state.observe(token,base[key],True)
                    seq.append(token)
            for i,mode,state,seq,counts in jobs:
                out.writerow([seed,mode,*names[offset+i],*metrics(seq,batch[i,64:].tolist()),*counts])
            f.flush()


def factory(row,mode):
    granularity,feedback = mode.split('_')
    return Predictor(row,granularity=='local',feedback)


if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT,MODES,factory)
