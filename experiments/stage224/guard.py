"""Replay a two-tier FIFO incrementally and detect repetitions in generated output."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage223'))
from rollout import T,np,trial
from history import read,packed,inputs,score,unique


class Cache:
    def __init__(self,prompt):
        self.tables = {3:{},2:{}}
        self.hist = []
        for token in prompt[1:]:
            self.push(token)

    def slots(self):
        for k,table in self.tables.items():
            if len(self.hist)>=k:
                key = tuple(self.hist[-k:])
                addr = (key[0]+8*key[1])%64
                yield key,table.setdefault(addr,{})

    def push(self,token):
        for key,entries in self.slots():
            if key not in entries and len(entries)==2:
                del entries[next(iter(entries))]
            entries[key] = token
        self.hist.append(token)

    def query(self):
        for key,entries in self.slots():
            if key in entries:
                return entries[key]
        return -1


def repeats(seq,token,k,span=32):
    if len(seq)<k:
        return False
    suffix = seq[len(seq)-k+1:]+[token]
    return any(seq[j:j+k]==suffix for j in range(max(0,len(seq)-span),len(seq)-k+1))


def allow(mode,seq,streak,alt):
    if mode=='base' or alt<0:
        return False
    if mode.startswith('cap'):
        return streak<int(mode[3:])
    if mode.startswith('gram'):
        return not repeats(seq,alt,int(mode[4:]))
    if mode=='run':
        return len(seq)<2 or seq[-2:]!=[alt,alt]
    assert mode=='tiers'
    return True


def corpus(source=ROOT.parent/'stage124'):
    with np.load(source/'tokens.npz',allow_pickle=False) as archive:
        names = [(k,i) for k in archive.files for i in range(len(archive[k]))]
        truth = T.tensor(np.concatenate([archive[k] for k in archive.files]),dtype=T.long)
    return names,truth


def scorer(seed):
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    model = trial.make('A',34101,'eager').eval()
    def logits(x):
        h = model.emb(x)
        for block in model.blocks:
            h = block(h)
        _,_,v,_ = inputs(model.norm(h[:,-1]),q,s)
        return score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
    return logits


def metrics(seq,target):
    correct = [int(a==b) for a,b in zip(seq,target)]
    prefix = correct.index(0) if 0 in correct else len(seq)
    longest = run = 1
    for a,b in zip(seq,seq[1:]):
        run = run+1 if a==b else 1
        longest = max(longest,run)
    grams = {tuple(seq[i:i+4]) for i in range(len(seq)-3)}
    return [len(seq),sum(correct),prefix,len(set(seq)),len(seq)-3-len(grams),longest]


@T.no_grad()
def evaluate(seed,root,modes,decide):
    names,truth = corpus()
    logits = scorer(seed)
    with (root/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for mode in modes:
            for offset in range(0,len(names),64):
                batch = truth[offset:offset+64]
                x = batch[:,:64].clone()
                states = [Cache(row) for row in x.tolist()]
                seqs = [[] for _ in states]
                streak = [0]*len(x)
                counts = [[0]*3 for _ in states]
                for step in range(32):
                    z = logits(x)
                    base = z.argmax(1).tolist()
                    for i,state in enumerate(states):
                        alt = state.query()
                        token,take = decide(mode,seqs[i],streak[i],alt,base[i],z[i])
                        streak[i] = (streak[i]+1)*take
                        counts[i][0] += alt>=0
                        counts[i][1] += take
                        counts[i][2] += token!=base[i]
                        state.push(token)
                        seqs[i].append(token)
                    x = T.cat([x,T.tensor([[seq[-1]] for seq in seqs])],1)
                for i,seq in enumerate(seqs):
                    out.writerow([seed,mode,*names[offset+i],*metrics(seq,batch[i,64:].tolist()),*counts[i]])
            f.flush()


def decide(mode,seq,streak,alt,base,z):
    take = allow(mode,seq,streak,alt)
    return (alt if take else base),take


MODES = ['base','tiers','cap1','cap2','cap4','run','gram2','gram3','gram4']
if __name__=='__main__':
    evaluate(int(sys.argv[1]),ROOT,MODES,decide)
