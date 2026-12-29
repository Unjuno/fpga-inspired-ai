"""Running integer weighted-value and denominator state with power-of-two updates."""
import csv
import copy
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
for stage in (99,80):
    sys.path.insert(0,str(ROOT.parent/f'stage{stage}'))
from lattice import T,trial,evaluate,blocks,weights,lookup,grid
from bus import capture


def rescale(x,d,mode):
    # Valid states have magnitude below 2^29. Larger shifts have the same effect.
    d = d.clamp_max(30)
    q = x>>d
    if mode=='floor':
        return q
    assert mode=='even'
    bias = ((1<<d)>>1)-((d>0)&((q&1)==0)).int()
    return (x+bias)>>d


def accumulate(q,k,v,scale,table,guard,mode,reverse,stats):
    assert q.size(2)<=128
    vq = (v/scale).round().clamp(-127,127)
    high = T.full_like(q[...,:1],-T.inf)
    state = T.zeros((*q.shape[:-1],25),dtype=T.int32)
    for scores,values in blocks(q,k,vq,16,reverse):
        z = grid(scores)
        peak = T.maximum(high,(z.amax(-1,keepdim=True)/64).ceil())
        safe = T.where(peak.isfinite(),peak,0.)
        shift = T.where(high.isfinite(),safe-high,0.).int()
        code = (safe*64-z).clamp(0,8192).int()
        w = weights(code,table,10,'nearest')
        # Every product and every possible partial sum in a 16-term tile fits
        # the exact integer range of FP32. Convert immediately to signed int32.
        tile = T.cat((w.sum(-1,keepdim=True,dtype=T.int32),(w.float()@values).int()),-1)
        state = rescale(state,shift,mode)+(tile<<guard)
        stats[0] = max(stats[0],int(state[...,0].max()))
        stats[1] = max(stats[1],int(state[...,1:].abs().max()))
        high = peak
    assert (state[...,0]>0).all()
    return (state[...,1:].float()/state[...,:1].float())*scale


def variant(dense,scales,guard,mode,reverse,stats):
    m = copy.deepcopy(dense)
    table = (lookup(6)*1024).round().int()
    for i,b in enumerate(m.blocks):
        def aggregates(x,cache=None,offset=0,att=b.att,s=scales[i]):
            assert cache is None and offset==0
            q,k,v = att.project(x,0)
            return accumulate(q,k.repeat_interleave(2,1),v.repeat_interleave(2,1),
                              s,table,guard,mode,reverse,stats).transpose(1,2)
        b.att.aggregates = aggregates
    return m


def main():
    dense = trial.make('A',34101,'eager').eval()
    cal = T.load(trial.R/'input_A_34101.pt',weights_only=True)[:2]
    samples = capture(dense,cal)
    scales = [(T.from_numpy(samples[i,'V']).abs().amax((0,1)).clamp_min(1e-12)/127)
              .view(1,2,1,24).repeat_interleave(2,1) for i in range(3)]
    variants,stats = {},{}
    for guard in (0,2,4):
        for mode in ('floor','even'):
            for rev in (0,1):
                key = guard,mode,rev
                stats[key] = [0,0]
                variants[key] = variant(dense,scales,*key,stats[key])
    evaluate(dense,variants,'guard mode reverse',ROOT/'raw.csv')
    with (ROOT/'peaks.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        out.writerow('guard mode reverse denominator numerator'.split())
        for key,values in stats.items():
            out.writerow([*key,*values])


if __name__=='__main__':
    main()
