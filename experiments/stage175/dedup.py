"""Deduplicate complete code sequences while preserving multiplicity."""
from pathlib import Path
import csv
import sys
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage174'))
from quantized import T,features,load,packed,inputs


def unique(ids):
    codes,inverse,count = ids.T.unique(dim=0,return_inverse=True,return_counts=True)
    first = T.full((len(codes),),2048).scatter_reduce_(0,inverse,T.arange(2048),reduce='amin')
    order = first.argsort()
    return codes[order].T.contiguous(),order.argsort()[inverse],first[order],count[order]


def main():
    _,_,test = features()
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('seed warm input classes tokens winner_errors peak_logp_error naive_nll correct_nll'.split())
        for seed in (116,117,118):
            for warm in (0,4):
                c,ids = load(seed,warm)
                _,q,s = packed(c,ids)
                codes,inverse,first,count = unique(ids)
                assert T.equal(codes[:,inverse],ids)
                for key,h,y in test:
                    errors = 0
                    peak = naive = nll = 0.
                    for a,t in zip(h.split(128),y.split(128)):
                        _,_,v,scale = inputs(a,q,s)
                        def project(index):
                            return v.gather(2,index[:,None,:].expand(-1,len(a),-1)).sum(0,dtype=T.int32)
                        full = project(ids)
                        reduced = project(codes)
                        assert T.equal(reduced[:,inverse],full)
                        errors += int((first[reduced.argmax(1)]!=full.argmax(1)).sum())
                        logits = reduced.double()*scale.double()
                        logp = logits-T.logsumexp(logits+count.double().log(),1,keepdim=True)
                        control = (full.double()*scale.double()).log_softmax(1)
                        peak = max(peak,float((logp[:,inverse]-control).abs().max()))
                        target = inverse[t,None]
                        naive -= float(logits.log_softmax(1).gather(1,target).sum())
                        nll -= float(logp.gather(1,target).sum())
                    out.writerow([seed,warm,key,len(count),len(y),errors,peak,naive,nll])
                f.flush()


if __name__=='__main__':
    main()
