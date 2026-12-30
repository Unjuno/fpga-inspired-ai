"""Compare progressive certificates on reference and self-fed 32-token suffixes."""
from pathlib import Path
import sys
import csv
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage264'))
from certify import T,trial,both,read,packed,unique,inputs,score

PLAN = [3,11,19,32]


@T.no_grad()
def run(seed,root=ROOT,modes=('reference','greedy'),mask=None):
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    names,rows = both()
    with (root/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for offset in range(0,len(rows),32):
            batch = rows[offset:offset+32]
            for mode in modes:
                seq = batch[:,:64]
                n = len(seq)
                hist = T.zeros(n,5,dtype=T.long)
                correct = T.zeros(n,dtype=T.long)
                vetoed = T.zeros(n,dtype=T.long)
                for step in range(32):
                    h = model.emb(seq)
                    for block in model.blocks:
                        h = block(h)
                    v = inputs(model.norm(h[:,-1]),q,s)[2]
                    z = score(v[:21],codes)[:,inv]+score(v[21:],index[21:])
                    keys = z.long()*2048-T.arange(2048)
                    top = keys.topk(33).values
                    # Anchors stay unmasked so a later step can restore any ID.
                    if mask:
                        mask(mode,seq[:,64:],keys)
                    winner = keys.amax(1)
                    token = (-winner)%2048
                    vetoed += winner!=top[:,0]
                    correct += token==batch[:,64+step]
                    current = v.transpose(0,1)
                    if step:
                        bound = (current-anchor).amax(-1).sum(1)
                        best = keys.gather(1,ids).cummax(1).values[:,[k-1 for k in PLAN]]
                        passed = best//2048>cuts+bound[:,None]
                        assert T.all(~passed | (best==winner[:,None]))
                        assert T.all(~passed[:,:-1] | passed[:,1:])
                        hist[T.arange(n),4-passed.sum(1)] += 1
                        refresh = ~passed[:,-1]
                    else:
                        refresh = T.ones(n,dtype=T.bool)
                        anchor = T.empty_like(current)
                        ids = T.empty((n,32),dtype=T.long)
                        cuts = T.empty((n,4),dtype=T.long)
                    anchor[refresh] = current[refresh]
                    ids[refresh] = (-top[refresh,:32])%2048
                    cuts[refresh] = top[refresh][:,PLAN]//2048
                    cuts[:,:3] |= 255
                    feed = batch[:,64+step] if mode=='reference' else token
                    seq = T.cat((seq,feed[:,None]),1)
                for i,counts in enumerate(hist.tolist()):
                    assert sum(counts)==31
                    attempts = sum(counts[:4])
                    candidates = sum(k*v for k,v in zip(PLAN+[32],counts))
                    checks = sum(k*v for k,v in zip([1,2,3,4,4],counts))
                    record = [seed,mode,*names[offset+i],int(correct[i]),*counts,
                              (32-attempts)*2944+candidates*8+checks*5]
                    if mask:
                        ids_out = seq[i,64:].tolist()
                        grams = set(zip(ids_out,ids_out[1:],ids_out[2:],ids_out[3:]))
                        record.extend([int(vetoed[i]),len(set(ids_out)),29-len(grams)])
                    out.writerow(record)
            f.flush()


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==1286 for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,correct,r3,r11,r19,r32,failed,cost\n'+''.join(parts))
