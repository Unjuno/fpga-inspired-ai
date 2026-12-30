"""Temporal top-K certificate for the exact integer winner."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage262'))
from events import T,trial,read,packed,unique,inputs,score,both


def tables(seq,model,q,s,index,codes,inv):
    for batch in seq.split(32):
        h = model.emb(batch)
        for block in model.blocks:
            h = block(h)
        x = model.norm(h[:,:-1]).reshape(-1,96)
        values,logits = [],[]
        for part in x.split(512):
            v = inputs(part,q,s)[2]
            values.append(v.transpose(0,1))
            logits.append(score(v[:21],codes)[:,inv]+score(v[21:],index[21:]))
        yield T.cat(values).reshape(len(batch),95,24,16),T.cat(logits).reshape(len(batch),95,-1)


def replay(v,z,codes,k,kind,shift=0):
    # Rank by (score, -ID) even when the boundary cuts a tie.
    keys = z.long()*2048-T.arange(z.size(-1))
    top = keys.topk(k+1,sorted=True).values
    ids = (-top[:,:,:k])%2048
    cutoff = top[:,:,k]//2048
    anchor = T.zeros(len(z),dtype=T.long)
    row = T.arange(len(z))
    skips = changed = 0
    for t in range(1,95):
        current = v[:,t]
        previous = (v[row,anchor]>>shift)<<shift
        delta = (current-previous).transpose(0,1)
        if kind=='independent':
            bound = delta.amax(2).sum(0)
        else:
            bound = score(delta[:21],codes).amax(1)+delta[21:].amax(2).sum(0)
        candidates = ids[row,anchor]
        best = keys[:,t].gather(1,candidates).amax(1)
        accept = best//2048 > cutoff[row,anchor]+bound
        assert T.all(~accept | (best==keys[:,t].amax(1)))
        skips += int(accept.sum())
        changed += int((accept & (candidates[:,0]!=(-best)%2048)).sum())
        anchor = T.where(accept,anchor,t)
    return skips,changed


@T.no_grad()
def run(seed,root,settings):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    _,rows = both()
    with (root/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for name,seq in [('earlier',rows[:319]),('newer',rows[319:])]:
            totals = T.zeros((len(settings),2),dtype=T.long)
            correct = 0
            for batch,(v,z) in zip(seq.split(32),tables(seq,model,q,s,index,codes,inv)):
                correct += int((z.argmax(-1)==batch[:,1:]).sum())
                for j,setting in enumerate(settings):
                    totals[j] += T.tensor(replay(v,z,codes,*setting))
            for setting,counts in zip(settings,totals.tolist()):
                out.writerow([seed,name,*setting,len(seq)*95,correct,*counts])
            f.flush()


def collect(root,settings):
    parts = [(root/f'rows_{s}.csv').read_text() for s in (116,117,118)]
    assert all(len(p.splitlines())==2*len(settings) for p in parts)
    (root/'raw.csv').write_text('seed,dataset,k,bound,shift,tokens,correct,skips,changed\n'+''.join(parts))


if __name__=='__main__':
    settings = [(k,kind,0) for k in (1,2,4,8,16,32) for kind in ('independent','prefix')]
    if len(sys.argv)>1:
        run(int(sys.argv[1]),ROOT,settings)
    else:
        collect(ROOT,settings)
