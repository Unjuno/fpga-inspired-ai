"""Remove the positive RMS factor from final greedy and top-k ranking."""
import csv
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage102'))
from rsqrt import T,trial,approximate,table
from block import domains


@T.no_grad()
def main():
    m = trial.make('A',34101,'eager').eval()
    print('fold',m.norm.fold)
    rom = table(3,'split')
    with (ROOT/'raw.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('domain mode tokens flips top5_changed ties kl delta_nll max_logit_err'.split())
        for domain,bs in domains().items():
            stats = {k:[0,0,0,0.,0.,0.] for k in ('omit','rough','defer','fold_gain')}
            count = 0
            gain = T.ones_like(m.norm.g) if m.norm.fold else m.norm.g
            w = m.emb.weight
            for x,target in bs:
                h = m.emb(x)
                for b in m.blocks:
                    h = b(h)
                ref = T.nn.functional.linear(m.norm(h),w)
                T.testing.assert_close(ref,m(x),rtol=0,atol=0)
                z = h.square().mean(-1,keepdim=True)+1e-5
                raw = T.nn.functional.linear(h*gain,w)
                variants = {'omit':raw,
                            'rough':T.nn.functional.linear(h*approximate(z,rom,'split',0)*gain,w),
                            'defer':raw*T.rsqrt(z),
                            'fold_gain':T.nn.functional.linear(h,w*gain)}
                top = ref.topk(6).indices
                a = ref.double().log_softmax(-1)
                p = a.exp()
                count += target.numel()
                for key,y in variants.items():
                    s = stats[key]
                    values,idx = y.topk(6)
                    s[0] += int((idx[...,0]!=top[...,0]).sum())
                    s[1] += int((idx[...,:5].sort().values!=top[...,:5].sort().values).any(-1).sum())
                    s[2] += int((values[...,0]==values[...,1]).sum())
                    diff = a-y.double().log_softmax(-1)
                    s[3] += float((p*diff).sum())
                    s[4] += float(diff.gather(-1,target.unsqueeze(-1)).sum())
                    s[5] = max(s[5],float((y-ref).abs().max()))
            for key,(flips,changed,ties,kl,nll,err) in stats.items():
                out.writerow([domain,key,count,flips,changed,ties,kl/count,nll/count,err])
            f.flush()


if __name__=='__main__':
    main()
