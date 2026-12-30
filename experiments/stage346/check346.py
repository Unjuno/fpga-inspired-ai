"""Differential test native kernels against every cached Stage 340 position."""
from pathlib import Path
import csv
import sys
import tempfile
ROOT = Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'stage344'))
from native344 import T,setup,corpus,MODES,build,cluster,inputs,backbone,blocked


@T.inference_mode()
def run(api,seed):
    model,(q,s,codes,inv,index) = setup(seed)
    assert codes.shape==(21,128) and index.shape==(24,2048) and inv.shape==(2048,)
    assert T.equal(codes[:,inv],index[:21]) and 0<=index.min() and index.max()<16
    arrays = [a.byte().contiguous() for a in (codes.T,inv,index.T)]
    ptrs = [a.data_ptr() for a in arrays]
    cuts = cluster.MAPS['270'][1].int().contiguous()
    m = (1023*s/s.max()).round().int()
    with (ROOT.parent/'stage340/raw.csv').open() as f:
        expected = {(r['mode'],r['input'],int(r['window']),int(r['step'])):(int(r['winner']),int(r['skip']))
                    for r in csv.DictReader(f) if int(r['seed'])==seed and r['path']=='kv'}
    names,rows = corpus(ROOT.parent/'stage329')
    with (ROOT/f'rows_{seed}.csv').open('w') as f:
        out = csv.writer(f,lineterminator='\n')
        for start in range(0,len(rows),64):
            batch = rows[start:start+64]
            for mode in MODES:
                seq = batch[:,:64]
                states = [api.create_cache() for _ in batch]
                caches = model.caches(len(batch),96)
                totals = [0]*len(batch)
                try:
                    for t in range(32):
                        hidden = backbone(model,seq,caches)
                        x = cluster.quantize(hidden).contiguous()
                        products = (x.view(-1,24,1,4).transpose(0,1)*q[:,None,:,:]).sum(3,dtype=T.int32)
                        table = (products*m+256)>>9
                        assert T.equal(table,inputs(hidden,q,s)[2])
                        table = table.transpose(0,1).contiguous()
                        wins = []
                        for i,state in enumerate(states):
                            ban = T.zeros(2048,dtype=T.uint8)
                            if mode=='full3':
                                for token in blocked(seq[i,64:].tolist(),3,32):
                                    ban[token] = 1
                            args = (table[i].data_ptr(),*ptrs,x[i].data_ptr(),cuts.data_ptr(),ban.data_ptr())
                            full = api.evaluate(None,*args)
                            code = api.evaluate(state,*args)
                            win,skip = expected[mode,*names[start+i],t]
                            assert full==win and code==win+2048*skip
                            totals[i] += skip
                            wins.append(code%2048)
                        feed = batch[:,64+t] if mode=='reference' else T.tensor(wins)
                        seq = T.cat((seq,feed[:,None]),1)
                finally:
                    for state in states:
                        api.destroy_cache(state)
                for i,total in enumerate(totals):
                    out.writerow([seed,mode,*names[start+i],32,total,0,0])


if __name__=='__main__':
    if len(sys.argv)>1:
        with tempfile.TemporaryDirectory() as tmp:
            run(build(tmp),int(sys.argv[1]))
    else:
        parts = [(ROOT/f'rows_{s}.csv').read_text() for s in (116,117,118)]
        assert all(len(p.splitlines())==369 for p in parts)
        (ROOT/'raw.csv').write_text('seed,mode,input,window,positions,skips,id_errors,skip_errors\n'+''.join(parts))
