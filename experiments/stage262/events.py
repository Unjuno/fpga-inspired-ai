"""Reuse four-lane integer projections until a lane exits its deadband."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage244'))
from split_gate import both
from guard import trial,T,read,packed,unique,score,inputs

MODES = ('dense','0','2','4','8','16','32','64')


def hold(codes,mode):
    if mode=='dense':
        return codes,codes.numel()//4
    state = codes[:,0]
    held = [state]
    writes = state.numel()//4
    for row in codes.unbind(1)[1:]:
        emit = (row-state).abs().amax(-1,keepdim=True)>int(mode)
        state = T.where(emit,row,state)
        held.append(state)
        writes += int(emit.sum())
    return T.stack(held,1),writes


@T.no_grad()
def run(seed,root=ROOT,modes=MODES,policy=hold):
    _,rows = both()
    model = trial.make('A',34101,'eager').eval()
    c,index = read(seed,128,4,188)
    _,q,s = packed(c,index)
    codes,inv,*_ = unique(index[:21])
    with (root/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for dataset,seq in [('earlier',rows[:319]),('newer',rows[319:])]:
            hidden = []
            for batch in seq.split(32):
                h = model.emb(batch)
                for block in model.blocks:
                    h = block(h)
                hidden.append(model.norm(h[:,:-1]))
            x = T.cat(hidden)
            a = (x/(x.abs().amax(-1,keepdim=True).clamp_min(1e-12)/127)).round().int()
            a = a.reshape(len(seq),95,24,4)
            targets = seq[:,1:].flatten()
            for mode in modes:
                held,writes = policy(a,mode)
                preds = []
                for i,b in enumerate(held.reshape(-1,24,4).split(512)):
                    p = (b.transpose(0,1).unsqueeze(2)*q[:,None,:,:]).sum(3,dtype=T.int32)
                    v = (p*(1023*s/s.max()).round().int()+256)>>9
                    if mode=='dense':
                        ref = inputs(x.reshape(-1,96)[i*512:i*512+len(b)],q,s)[2]
                        assert T.equal(v,ref)
                    preds.append((score(v[:21],codes)[:,inv]+score(v[21:],index[21:])).argmax(1))
                pred = T.cat(preds)
                if mode=='dense':
                    base = pred
                fields = writes if isinstance(writes,tuple) else (writes,)
                out.writerow([seed,dataset,mode,len(pred),*fields,int((pred==targets).sum()),
                              int((pred!=base).sum()),int((held-a).abs().max())])
                f.flush()


if __name__=='__main__':
    if len(sys.argv)>1:
        run(int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==2*len(MODES) for p in parts)
        (ROOT/'raw.csv').write_text('seed,dataset,mode,tokens,writes,correct,flips,max_error\n'+''.join(parts))
