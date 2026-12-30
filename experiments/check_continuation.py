"""Audit recorded continuation tables without rerunning timing jobs."""
from pathlib import Path
import csv
import json
import math

root = Path(__file__).resolve().parent


def rows(stage, count):
    folder = root/f'stage{stage}'
    if stage==37:
        data = [json.loads(line) for line in (folder/'raw.jsonl').read_text().splitlines()]
    else:
        with (folder/'raw.csv').open() as f:
            data = list(csv.DictReader(f))
    assert len(data)==count, (stage,len(data))
    for r in data:
        assert None not in r and None not in r.values()
        assert all(str(v).lower() not in ('nan','inf','-inf') for v in r.values())
    return data


def main():
    counts = [90,180,132,54,240,72,432,864,36,48,480,60,192,375,506,36,288,54,144,81,270,24,24,96,24,48,108,108,90,72,90,72,48,432,216,36,180,288,864,864,756,33,33,15,6,288,27,384,432,69,544,45,24,36,18,96,18,63,36,36,144,24,48,54,72,36,54,54,48,48,12,1360,130,468,2992,1020,680,518,592,76,518,2560,2304,1024,16,45,1152,18,1344,432,12,504,21,864,864,18,12,1008,9,48,24,9,18,9,12,96,6,20,18,18,12,12,15,6,6,44,40,12,504,432,576,36,960,36,1512,45,72,36,72,144,24,12,384,12,192,288,144,15,384,144,144,9,264,72,216,6,90,6,9,3,2376,9,1848,1584,1320,144,792,1320,2640,3168,3168,84,180,96,108,24,24,12,6,12,12,6,6,6,212,84,12,36,72,36,144,6,6,48,3,150,6,3,288,8613,6,4785,3,56,5742,5742,12,7656,30,30,30,7656,6,3,4785,5742,6699,4860,72,7716,13503,15,15,9645,3,13503,15432,17361,9,6162,9,9,15432,3858,15432,12,3456,48,114,72,60,9,132,48,72,72,72,6,72,12,9,72,15,414,72,60,3858,7716,28935,28935,6,24,57870,34722,18,96,69444,18,57870,30,46296,39,15,34470,24,24,34470,30,36,36,41364,583,28890,30,583,30,4656,240,10008,24,280,5820,300,10854,27,30,5820,300,9558,27,9312,480,583,60,22140,20,18946,18,6642,15,15,15,18,27,10,70848,432,432,540,384,864,1107,2480,1728,1107,1536,1107,1719,3072,864,2700,384,1920,576,96,96,96,216,72,81,6700,400,15,10,4160,3360,384,384,192,3456,864,864,864,576,192,300,270,600,432,180,600,144,216,320,640,80,100,200,288,288,324,216,450,972,7,3,1152,160,6,480,3,78,9,16,448,384,18,9,24,9,256,1024,18,6,16,704,6,6,6,12,6,20,72,6,6,18,6,8,576,864,480,6,432,6,96,6144,1536,48,300,1728,24,12,36,12,12,108,15,18,9,48,30,78,144,72,12,60,2160,144,144,36,12,18,27,18,24,27,18,18,27,3,27,18,27,36,21,15,30,36,36,4,12,4,512,16,18,72,18,9,96,48,15,3,80,60,15,360,9,6,128,96,24,24,9,3,96,72,18,48,12,6,96,128,96,24,96,8,1920,192,12,4,12,144,3,30,96,12,8064,2880,84,2880,1920,24,8064,48,4,1344,2304,24,6912,48,4,960,24,5760,48,4,2048,5376,10240,80,5,72,120,72,24,8,192,48,72,108,84,90,8,8,8,16,6,3,8,3,8,6,18,17,4,12,24,6,24]
    data = {i:rows(i,n) for i,n in enumerate(counts,35)}
    for i in (35,36):
        for r in data[i]:
            assert int(r['bytes'])<=1024*int(r.get('cap',r.get('cap_kib')))
    for r in data[37]:
        assert len(r['ns'])==len(r['losses'])==12 and r['grad_rel']<1e-5
    for limit in ('0','2'):
        ref = next(r for r in data[38] if (r['family'],r['bits'],r['signed'],r['limit'])
                   ==('both','8','1',limit))
        total = sum(int(r['partial'])+int(r['accumulation']) for r in data[39]
                    if r['limit']==limit and r['normalize']=='1' and r['tile']=='1')
        assert total==int(ref['adds'])
    for divisor in ('2','4','8'):
        baseline = next(r for r in data[40] if (r['family'],r['divisor'],r['banks'],
                        r['layout'],r['balanced'])==('both',divisor,'4','cyclic','0'))
        total = sum(int(r['cycles']) for r in data[41] if r['width']=='1'
                    and r['broadcast']=='0' and r['divisor']==divisor)
        assert total==int(baseline['cycles'])
    assert all(int(r['cycles'])>=int(r['lower']) for r in data[42])
    lut = {(r['matrix'],r['column']):r['lut4'] for r in data[43] if r['mode']=='csd'}
    for r in data[44]:
        if r['k']=='4' and r['mode']=='csd':
            assert lut[r['matrix'],r['column']]==r['luts']
    assert all(int(r['registers'])<=int(r['unshared']) for r in data[45])
    for r in data[46]:
        if float(r['fraction'])==0:
            assert r['nll']==r['ref']
    for r in data[48]:
        assert float(r['max_pair_error'])<1e-4
        if r['variant'].startswith('compact'):
            ref = next(a for a in data[47] if a['cal_seed']=='34101' and
                       a['group']=='8' and a['order']=='native' and a['policy']=='static'
                       and a['removed']==r['variant'][7:])
            assert abs(float(r['nll'])-float(ref['nll']))<1e-6
    for r in data[50]:
        if r['fit']=='none' and r['split']!='archive':
            doc = [a for a in data[49] if a['kind']==r['split'] and a['rule']=='static'
                   and a['removed']==r['removed']]
            nll = sum(float(a['nll'])*int(a['tokens']) for a in doc)/sum(int(a['tokens']) for a in doc)
            assert abs(nll-float(r['nll']))<1e-6
    for r in data[51]:
        if r['seed']=='34101' and r['tokens']=='2304':
            match = next(a for a in data[52] if a['domain']==r['split']
                         and a['width']==r['width'] and a['repair']=='1')
            assert abs(float(r['nll'])-float(r['ref'])-float(match['delta_nll']))<1e-6
    for r in data[54]:
        if r['policy']=='standard' and int(r['bits'])>=4:
            ref = next(a for a in data[53] if a['domain']==r['domain'] and
                       a['width']==r['width'] and a['bits']==r['bits'] and a['limit']=='0')
            assert ref['adds']==r['adds'] and abs(float(ref['kl'])-float(r['kl']))<1e-7
    assert all(int(r['local'])<=int(r['level'])<=int(r['fixed']) for r in data[55])
    for a,b in zip(data[56],data[57]):
        assert all(a[k]==b[k] for k in ('matrix','row','order'))
        assert a['luts']==b['fixed_luts'] and a['levels']==b['fixed_levels']
    baseline = {(r['bits'],r['group'],r['domain']):r for r in data[61] if r['mode']=='pow2'}
    for stage,field,value in [(62,'order','native'),(64,'mode','pow2'),(65,'fraction','0')]:
        for r in data[stage]:
            if r[field]==value:
                ref = baseline[r['bits'],r['group'],r['domain']]
                for k in ('kl','flips','delta_nll'):
                    assert abs(float(ref[k])-float(r[k]))<1e-7,(stage,k,r)
    for r in data[63]:
        if r['alpha']=='0.0' and r['weight_bits']=='32':
            ref = next(a for a in data[62] if a['bits']=='4' and a['group']=='32'
                       and a['domain']==r['domain'] and a['order']==r['order'])
            assert abs(float(ref['kl'])-float(r['kl']))<1e-7
    for r in data[66]:
        if r['fraction']=='4' and r['policy']=='zero':
            ref = next(a for a in data[65] if all(a[k]==r[k] for k in
                       ('fraction','domain','bits','group')))
            assert abs(float(r['kl'])-float(ref['kl']))<1e-9
    for stage,count in [(65,30),(66,24)]:
        with (root/f'stage{stage}'/'ranges.csv').open() as f:
            ranges = list(csv.DictReader(f))
        assert len(ranges)==count
        for r in ranges:
            assert int(r['total'])==40192*3*192//int(r['group'])
            assert 0<=int(r['below'])+int(r['above'])<=int(r['total'])
    for r in data[68]:
        if r['guard']=='8':
            assert float(r['exact'])==1 and float(r['rmse'])==0
    for r in data[70]:
        if int(r['bits'])>=17:
            ref = next(a for a in data[67] if a['domain']==r['domain'] and
                       a['guard']=='0' and a['mode']=='even')
            for k in ('kl','flips','delta_nll'):
                assert abs(float(ref[k])-float(r[k]))<1e-9
    for r in data[71]:
        ref = next(a for a in data[69] if a['mode']=='sat' and
                   all(a[k]==r[k] for k in ('domain','layer','bits')))
        assert ref['overflow']==r['final'] and ref['values']==r['values']
        assert int(r['final'])<=int(r['prefix'])<=int(r['possible'])<=int(r['values'])
    def lookup(stage,fields):
        result = {tuple(r[k] for k in fields.split()):r for r in data[stage]}
        assert len(result)==len(data[stage])
        return result
    prefix = lookup(71,'domain layer bits order')
    replay = lookup(72,'domain layer bits width')
    layout = lookup(73,'domain layer bits width policy')
    queues = lookup(74,'domain layer bits policy trace service capacity')
    for (d,i,b,w),r in replay.items():
        assert int(r['replayed'])==int(w)*int(r['retries'])
        if d!='cal' and b!='14':
            ref = prefix[d,i,b,'native']
            assert (r['flags'],r['changed'])==(ref['prefix'],ref['final'])
    for (d,i,b,w,policy),r in layout.items():
        if policy=='native':
            assert r['replayed']==replay[d,i,b,w]['replayed']
    for (d,i,b,policy,trace,service,cap),r in queues.items():
        assert r['events']==layout[d,i,b,'8',policy]['retries']
        assert int(r['cycles'])>=int(r['tiles'])+int(r['stall'])
    for r in data[75]:
        ref = queues[r['domain'],r['layer'],r['bits'],r['policy'],'observed',
                     r['service'],r['capacity']]
        assert (r['tiles'],r['events'])==(ref['tiles'],ref['events'])
        if r['kind']=='serial':
            assert r['cycles']==ref['cycles']
    for stage in range(76,80):
        runs = lookup(stage,'width policy seed')
        for (width,policy,seed),row in runs.items():
            assert float(row['MHz'])>0 and int(row['cells'])>0
            for other in ('1','2','3'):
                assert all(row[k]==runs[width,policy,other][k]
                           for k in ('luts','carries','dffs','cells'))
            if stage==79:
                direct = lookup(78,'width policy seed')[width,'shared',seed]
                assert int(row['dffs'])==int(direct['dffs'])+5
    parallel = lookup(80,'domain layer kind mode width')
    serial = lookup(82,'domain layer kind mode lanes order')
    for (d,i,k,m,w),r in parallel.items():
        assert int(r['inverted'])<=int(r['plain'])
        if w=='8' and m!='sign':
            ref = serial[d,i,k,m,'48','native']
            assert all(ref[c]==r[c] for c in ('plain','inverted','flags'))
    for r in data[83]:
        lanes = r['lanes']
        if lanes in ('4','8','16'):
            ref = serial[r['domain'],r['layer'],r['kind'],r['mode'],lanes,'native']
            assert r['changes']==ref['inverted' if r['invert']=='1' else 'plain']
    quality = lookup(81,'bits kind domain')
    for r in data[84]:
        assert int(r['bytes_per_token'])==18*(int(r['kb'])+int(r['vb']))
        if r['kb']==r['vb'] and r['kb'] in ('4','6','8'):
            ref = quality[r['kb'],'KV',r['domain']]
            assert all(abs(float(ref[c])-float(r[c]))<1e-9 for c in ('kl','flips','delta_nll'))
    paired = lookup(85,'stage kind seed kb')
    for (stage,kind,seed,kb),r in paired.items():
        assert int(kb)+int(r['vb'])==12
        assert r['tokens']==paired[stage,kind,seed,'6']['tokens']
        assert 0<=int(r['flips'])<=int(r['tokens']) and float(r['kl'])>=0
    silu = lookup(86,'domain mode intervals')
    for (domain,mode,n),r in silu.items():
        if mode=='fold':
            assert all(r[k]==silu[domain,'full','0'][k] for k in ('kl','flips','delta_nll'))
    for stage in (87,89,91):
        runs = lookup(stage,'mode intervals seed')
        for (mode,n,seed),r in runs.items():
            assert float(r['MHz'])>0 and int(r['cells'])>0
            for other in ('1','2','3'):
                assert runs[mode,n,other]['cells']==r['cells']
    assert set(lookup(89,'mode intervals seed'))==set(lookup(91,'mode intervals seed'))
    tree = lookup(88,'domain mode intervals')
    for key,r in lookup(90,'domain mode intervals teacher').items():
        domain,mode,n,teacher = key
        if mode in ('equal','uniform','train'):
            assert tree[domain,mode,n]['tokens']==r['tokens']
        if mode=='full' and teacher=='fixed':
            assert all(float(r[k])==0 for k in ('kl','flips','peak_logit'))
    for stage in (92,93,94,97):
        for r in data[stage]:
            assert 0<=int(r['flips'])<=int(r['tokens']) and float(r['kl'])>=0
            if stage==92 and r['coefficient']=='explicit':
                assert int(r['flips'])==0 and float(r['peak'])<1e-4
    with (root/'stage93'/'counts.csv').open() as f:
        weights = {r['fraction']:r for r in csv.DictReader(f) if r['mode']=='nearest'}
    for bits in ('6','8','10','12'):
        for lanes in ('4','8','16','32'):
            group = [r for r in data[95] if r['bits']==bits and r['lanes']==lanes]
            assert len(group)==9
            for field in ('zeros','valid'):
                assert sum(int(r[field]) for r in group)==int(weights[bits][field])
            for r in group:
                assert int(r['compact'])<=int(r['grouped'])<=int(r['dense'])
                assert int(r['shared_grouped'])<=int(r['shared_dense'])
    routes = lookup(96,'bits mode pipeline seed')
    for (bits,mode,pipe,seed),r in routes.items():
        assert float(r['MHz'])>0 and r['cells']==routes[bits,mode,pipe,'1']['cells']
    controls = lookup(97,'bits mode steps domain')
    for r in data[98]:
        if r['size']=='128':
            ref = controls[r['bits'],'nearest','-1',r['domain']]
            assert abs(float(r['kl'])-float(ref['kl']))<1e-8
    for stage in (98,99,100):
        for r in data[stage]:
            assert 0<=int(r['flips'])<=int(r['tokens']) and float(r['kl'])>=0
    for r in data[101]:
        assert 0<=int(r['zeros'])<=int(r['valid'])
        assert 0<=float(r['lost_mass'])<=float(r['tv'])+1e-6<=1.000001
    tables = lookup(102,'entries layout steps domain')
    for r in data[103]:
        if r['location']=='all':
            ref = tables[r['entries'],'split',r['steps'],r['domain']]
            assert r['kl']==ref['kl'] and r['flips']==ref['flips']
    corpus = {(r['stage'],r['kind']):r['tokens'] for r in data[85]}
    assert sum(map(int,corpus.values()))==109056
    for r in data[106]:
        assert r['tokens']==corpus[r['stage'],r['kind']]
        assert int(r['missed'])<=int(r['changed'])
    for r in data[105]:
        if r['mode']=='omit':
            for t in {x['threshold'] for x in data[107]}:
                batch = [x for x in data[107] if x['domain']==r['domain'] and x['threshold']==t]
                assert sum(int(x['changed']) for x in batch)==int(r['top5_changed'])
                assert sum(int(x['tokens']) for x in batch)==int(r['tokens'])
    for r in data[108]:
        assert int(r['missing'])<=int(r['rerank_errors'])<=int(r['tokens'])
        if r['size']=='5':
            assert r['coarse_errors']==r['missing']
    striped = lookup(109,'stage kind bits banks depth')
    for stage in (109,110,111):
        for r in data[stage]:
            assert r['tokens']==corpus[r['stage'],r['kind']]
            if stage==109:
                assert int(r['local_miss'])<=int(r['errors'])<=int(r['tokens'])
                continue
            assert int(r['conflicts'])<=int(r['missing'])<=int(r['errors'])<=int(r['tokens'])
            if r['layout']=='stripe':
                ref = striped[r['stage'],r['kind'],'6','16',r['depth']]
                assert r['errors']==ref['errors'] and r['missing']==ref['local_miss']
    baseline = lookup(112,'input layout depth')
    for stage in (112,113,114,115):
        for r in data[stage]:
            if r['input'] in ('uniform','text'):
                assert int(r['tokens'])==(30720 if r['input']=='uniform' else 87840)
                continue
            assert r['tokens']==baseline[r['input'],'global','0']['tokens']
            if stage==113:
                assert int(r['retries'])<=int(r['extra'])<=int(r['peak'])*int(r['retries'])
                if r['rank']=='8':
                    assert r['errors']==baseline[r['input'],r['layout'],'3']['errors']
            if stage==115:
                assert int(r['missing'])<=int(r['changed5'])<=int(r['tokens'])
    heads = lookup(116,'seed input layout depth')
    for r in data[116]:
        assert int(r['correct'])<=int(r['targets'])<int(r['tokens'])
        if r['seed']=='0':
            layout = 'graph' if r['layout']=='fixed' or r['layout']=='refit' else r['layout']
            assert r['errors']==baseline[r['input'],layout,r['depth']]['errors']
    for stage in (117,118):
        for r in data[stage]:
            ref = heads[r['seed'],r['input'],'global' if r['depth']=='0' else 'refit',r['depth']]
            assert r['tokens']==ref['tokens']
            assert int(r['missing'])<=int(r['errors'])<=int(r['tokens'])
            if stage==117:
                assert int(r['conflicts'])<=int(r['missing'])
                if r['bits']=='6':
                    assert r['errors']==ref['errors'] and r['missing']==ref['missing']
    for r in data[119]:
        assert r['dense']==r['gathered']
        if r['dense5']!=r['gathered5']:
            assert sum(x['input']==r['input'] and x['dense']==r['dense'] for x in data[119])==2
    routes = lookup(120,'bits depth pipeline seed')
    for (bits,d,pipe,seed),r in routes.items():
        assert float(r['MHz'])>0 and r['cells']==routes[bits,d,pipe,'1']['cells']
    keys = lookup(121,'seed input bits depth')
    for r in data[121]:
        assert int(r['missing'])<=int(r['errors'])<=int(r['tokens'])
    for r in data[122]:
        assert r['streams']=='2048' and r['errors']=='0'
    for r in data[123]:
        ref = keys[r['seed'],r['input'],'12','2']
        assert r['tokens']==ref['tokens']
        if r['shift']=='22':
            assert r['errors']==ref['errors'] and r['tied']==ref['tied']
        if r['shift'] in ('0','22'):
            assert r['clipped']=='0'
    shifts = lookup(124,'seed input mode')
    for stage in (124,126):
        for r in data[stage]:
            ref = shifts[r['seed'],r['input'],'fix16']
            assert r['tokens']==ref['tokens']
            assert int(r['missing'])<=int(r['errors'])<=int(r['tokens'])
            if stage==126 and r['shift']=='16':
                assert r['errors']==ref['errors'] and r['positive_clip']==ref['positive_clip']
    for stage,fields in ((125,'mode seed'),(127,'bits shift seed')):
        routes = lookup(stage,fields)
        for key,r in routes.items():
            assert float(r['MHz'])>0 and r['cells']==routes[key[:-1]+('1',)]['cells']
    positive = lookup(126,'seed input bits shift')
    for stage in (128,129):
        for r in data[stage]:
            ref = positive[r['seed'],r['input'],'11','16']
            assert r['tokens']==ref['tokens']
            assert int(r['floor'])+int(r['ceiling'])<=int(r['tokens'])
            assert int(r['missing'])<=int(r['errors'])<=int(r['tokens'])
            if stage==128 and r['offset']=='0':
                assert r['errors']==ref['errors'] and r['missing']==ref['missing']
    for stage,fields in ((130,'bits pipe seed'),(131,'lanes seed')):
        routes = lookup(stage,fields)
        for key,r in routes.items():
            assert float(r['MHz'])>0 and r['cells']==routes[key[:-1]+('1',)]['cells']
            if stage==131:
                assert int(r['cycles'])==16//int(r['lanes'])+1
    means = lookup(129,'seed input mode bits')
    for r in data[132]:
        ref = means[r['seed'],r['input'],'mean',r['bits']]
        assert r['tokens']==ref['tokens']
        assert int(r['count'])*int(r['stride'])<=16
        if r['count']=='16':
            assert all(r[k]==ref[k] for k in ('floor','ceiling','missing','errors'))
    for stage,fields in ((133,'count seed'),(134,'matrix group pipe seed'),
                         (135,'matrix group pipe seed'),(136,'rows seed')):
        routes = lookup(stage,fields)
        for key,r in routes.items():
            assert float(r['MHz'])>0 and r['cells']==routes[key[:-1]+('1',)]['cells']
    serial = lookup(135,'matrix group pipe seed')
    for r in data[136]:
        if r['rows']=='0':
            assert r['cells']==serial['blocks.0.ff.pack.weight','4','1',r['seed']]['cells']
    for stage in (137,138,139,141):
        routes = lookup(stage,'rows lanes mode seed')
        for key,r in routes.items():
            assert int(r['rows'])<=8*int(r['lanes'])
            assert float(r['MHz'])>0 and r['cells']==routes[key[:-1]+('1',)]['cells']
    planes = lookup(140,'row mode')
    for r in data[140]:
        assert int(r['patterns'])==65536
        assert int(planes[r['row'],'lut']['functions'])<=int(r['functions'])
    with (root/'stage139/cost.csv').open() as f:
        costs = list(csv.DictReader(f))
    assert len(costs)==24
    for r in costs:
        assert sorted(json.loads(r['indices']))==list(range(16))
        assert r['functions']==planes[r['row'],r['mode']]['functions']
    plans = lookup(142,'rows mode')
    for r in data[142]:
        assert int(r['active'])==int(r['unique'])+int(r['reused'])
        assert int(r['shared_cost'])<=int(r['private_cost'])
    sweeps = lookup(144,'rows initial sweep')
    for (n,mode,sweep),r in sweeps.items():
        if sweep=='0':
            assert r['cost']==plans[n,mode]['shared_cost']
        else:
            prev = sweeps[n,mode,str(int(sweep)-1)]
            assert int(prev['cost'])>=int(r['cost'])+int(r['edits'])
    for stage in (143,145,146,149):
        routes = lookup(stage,'rows lanes mode seed')
        for key,r in routes.items():
            assert float(r['MHz'])>0 and r['cells']==routes[key[:-1]+('1',)]['cells']
    for r in data[147]:
        assert int(r['checks'])==65536*int(r['rows'])
    mapped = lookup(148,'stage mode')
    for mode in ('compact','lut'):
        for k in ('luts','carries','dffs'):
            assert mapped['139',mode][k]==mapped['146',mode][k]
    traces = lookup(150,'mode source step')
    passes = lookup(151,'start source width extract')
    for source in ('modules','inline'):
        for k in ('luts','carries','dffs'):
            assert traces['lut',source,'final'][k]==passes['0',source,'1','1'][k]
    routes = lookup(152,'start width seed')
    for (start,width,seed),r in routes.items():
        assert float(r['MHz'])>0 and r['cells']==routes[start,width,'1']['cells']
    for stage in (153,154,155,157):
        for r in data[stage]:
            n = int(r['tokens'])
            assert 0<=int(r['correct'])<=n and 0<=int(r['flips'])<=n
            assert float(r['kl'])>=0 and float(r['nll'])>=0
            if stage==157:
                size = int(baseline[r['input'],'global','0']['tokens'])
            else:
                size = int(shifts[r['seed'],r['input'],'fix16']['tokens'])
            assert n*96==size*95
    for stage in (156,158):
        for r in data[stage]:
            samples = json.loads(r['samples_ns'])
            assert len(samples)==31 and min(samples)>0 and sorted(samples)[15]==int(r['median_ns'])
    tuned = lookup(154,'seed k epoch input')
    for r in data[159]:
        ref = tuned[r['seed'],r['k'],'4',r['input']]
        assert r['tokens']==ref['tokens']
        if r['format']=='fp32':
            assert all(r[k]==ref[k] for k in ('correct','flips','nll','kl'))
    assert (root/'stage159/head116.bin').stat().st_size==25824
    with (root/'stage160/overflow.csv').open() as f:
        over = list(csv.DictReader(f))
    assert len(over)==1 and int(over[0]['cells'])>int(over[0]['available'])
    for stage in (160,165,166,168):
        for r in data[stage]:
            expected = (int(r['ports']) if r['mode']=='ram' else 0) if stage==160 else (4 if stage==166 else 2)
            assert int(r['ram'])==expected and float(r['MHz'])>0
    for r in data[161]:
        assert int(r['peak'])<=15748
    waves = lookup(162,'width order ports')
    for r in data[163]:
        ref = waves[r['width'],r['order'],r['ports']]
        assert int(ref['independent'])<=int(r['cycles'])<=int(ref['lockstep'])
        if r['depth']=='1':
            assert r['cycles']==ref['lockstep']
        if r['depth']==ref['waves']:
            assert r['cycles']==ref['independent']
    narrowed = lookup(167,'bits width input')
    for r in data[164]:
        assert int(r['max_sum'])<=24*15748*((1<<int(r['bits']))-1)
    for r in data[169]:
        assert int(r['observed'])<=int(r['bound'])<32768
        if r['mode']=='baseline':
            ref = narrowed[r['bits'],'16',r['input']]
            assert r['changed']==ref['changed_float'] and r['observed']==ref['peak']
    original = lookup(153,'seed k metric input')
    for stage in (170,171,173,174,177):
        for r in data[stage]:
            if stage==173 or r.get('dataset')=='stage112':
                expected = int(baseline[r['input'],'global','0']['tokens'])*95//96
            else:
                ref = original[r['seed'],'0','dense',r['input']]
                expected = int(ref['tokens'])
                if r.get('method')=='dense':
                    assert ref['nll']==r['nll'] and ref['correct']==r['correct']
            assert int(r['tokens'])==expected and 0<=int(r['correct'])<=expected
    for r in data[172]:
        assert r['lanes']==r['ram'] and int(r['cycles'])==387+49152//int(r['lanes'])
    with (root/'stage173/codes.csv').open() as f:
        codes = {(r['seed'],r['warm']):int(r['unique_codes']) for r in csv.DictReader(f)}
    assert len(codes)==6
    for r in data[175]+data[176]:
        assert int(r['classes'])==codes[r['seed'],r['warm']]
    for r in data[175]:
        assert int(r['winner_errors'])==0 and float(r['peak_logp_error'])<1e-10
    for r in data[176]:
        assert int(r['cycles'])==390+6*int(r['classes']) and int(r['ram'])<=32
    prefixes = lookup(178,'seed input')
    sizes = {}
    for r in data[178]:
        n = int(r['classes'])
        assert sizes.setdefault(r['seed'],n)==n
        assert int(r['lookups'])==21*n+6144 and int(r['mismatches'])==0
    for r in data[179]:
        ref = prefixes[r['seed'],r['input']]
        assert r['classes']==ref['classes'] and r['tokens']==ref['tokens']
        assert int(r['errors'])==0 and int(r['candidates'])>=int(r['tokens'])
    for r in data[180]:
        assert int(r['words'])==7*sizes[r['seed']]+2048
        assert int(r['cycles'])==int(r['words'])+389
    for r in data[181]:
        assert int(r['bound_errors'])==0 and int(r['peak'])<=2048
    for r in data[180]+data[182]:
        assert 0<int(r['ram'])<=32 and float(r['MHz'])>0
    for r in data[183]:
        assert int(r['cycles'])==1536//int(r['lanes'])+2
        assert int(r['vectors'])==99 and int(r['ram'])==3
    for r in data[184]:
        assert int(r['cycles'])==7*sizes[r['seed']]+2048+392
        assert int(r['vectors'])==27 and int(r['ram'])<=32
    lookup(183,'lanes route')
    lookup(184,'seed route')
    baseline = lookup(177,'seed dataset input')
    sizes = {}
    for stage in (185,187):
        lookup(stage,'seed budget policy dataset input')
        for r in data[stage]:
            assert r['tokens']==baseline[r['seed'],r['dataset'],r['input']]['tokens']
            n = int(r['classes'])
            assert 1<=n<=int(r['budget'])
            assert sizes.setdefault((r['seed'],r['budget'],r['policy']),n)==n
            if stage==185:
                assert int(r['words'])==7*n+2048
            else:
                assert 0<=int(r['rare_hits'])<=min(int(r[k]) for k in ('rare','rare_predictions','correct'))
    lookup(186,'budget route')
    for r in data[186]:
        assert int(r['cycles'])==2440+7*sizes[r['seed'],r['budget'],'hot']
        assert int(r['vectors'])==27 and 0<int(r['ram'])<=32 and float(r['MHz'])>0
    for seed in (116,117,118):
        assert (root/f'stage185/{seed}_128_hot.bin').read_bytes()==(root/f'stage188/{seed}_128_1.bin').read_bytes()
    heads = lookup(185,'seed budget policy dataset input')
    small = lookup(187,'seed budget policy dataset input')
    weighted = lookup(188,'seed budget factor dataset input')
    for stage in (188,189):
        for key,r in lookup(stage,'seed budget factor dataset input').items():
            seed,b,f,d,k = key
            control = small[seed,'64','hot',d,k]
            assert all(control[col]==r[col] for col in ('tokens','rare'))
            assert int(r['rare_hits'])<=min(int(r[col]) for col in ('rare','rare_predictions','correct'))
            if stage==188 and f=='1':
                ref = control if b=='64' else heads[seed,b,'hot',d,k]
                assert r['correct']==ref['correct'] and r['nll']==ref['nll']
            if stage==189:
                ref = weighted[key] if b=='128' else heads[seed,b,'hot',d,k]
                assert r['classes']==ref['classes']
                assert abs(int(r['correct'])-int(ref['correct']))<=int(r['flips'])<=int(r['tokens'])
    bands = lookup(190,'seed factor dataset precision band')
    labels = ('top64','private','shared_seen','unseen')
    for seed,f,d,prec,label in bands:
        if label!='top64':
            continue
        stats = [bands[seed,f,d,prec,k] for k in labels]
        refs = [r for r in data[188 if prec=='fp32' else 189]
                if (r['seed'],r['factor'],r['dataset'],r['budget'])==(seed,f,d,'128')]
        assert sum(int(r['ids']) for r in stats)==2048
        for k,col in [('hits','correct'),('predictions','tokens'),('tokens','tokens')]:
            assert sum(int(r[k]) for r in stats)==sum(int(r[col]) for r in refs)
        assert sum(int(r['hits']) for r in stats[1:])==sum(int(r['rare_hits']) for r in refs)
    for (seed,policy,d,k),r in lookup(191,'seed policy dataset input').items():
        assert sum(int(r[label]) for label in labels)==int(r['correct'])
        ref = weighted[seed,'128','4',d,k]
        assert r['tokens']==ref['tokens'] and int(r['classes'])<=128
        if policy=='private':
            assert r['correct']==ref['correct'] and r['nll']==ref['nll']
    banks = lookup(192,'seed factor dataset input')
    for stage,fields in [(192,'factor'),(193,'method'),(194,'method rank'),(195,'precision rank')]:
        lookup(stage,'seed '+fields+' dataset input')
        for r in data[stage]:
            seed,d,k = r['seed'],r['dataset'],r['input']
            bypass = banks[seed,'0',d,k]
            assert r['targets']==bypass['targets'] and r['tokens']==bypass['tokens']
            assert 0<=int(r['hits'])<=min(int(r[col]) for col in ('targets','predictions','correct'))
            if stage==192 and r['factor']=='0':
                base = weighted[seed,'128','4',d,k]
                assert r['correct']==base['correct'] and r['nll']==base['nll'] and int(r['predictions'])==0
            if stage==194:
                assert int(r['bytes'])==530*int(r['rank'])+8
    for seed in (116,117,118):
        for factor in (1,4,16,64):
            assert (root/f'stage192/{seed}_{factor}.bin').stat().st_size==434*96*4
        for rank in (2,4,8,12,16,32):
            assert (root/f'stage195/{seed}_{rank}.bin').stat().st_size==530*rank*4
    acceptance = lookup(196,'seed method dataset permille')
    lookup(197,'seed method dataset gate percent')
    for r in data[196]+data[197]:
        native = acceptance[r['seed'],r['method'],r['dataset'],'-1']
        assert int(r['correct'])==int(r['baseline'])+int(r['hits'])-int(r['lost'])
        assert int(r['hits'])+int(r['lost'])<=int(r['taken'])<=int(r.get('calls',r['tokens']))
        if 'gate' in r:
            assert int(r['taken'])<=int(native['taken'])
            if r['percent']=='100':
                assert all(r[k]==native[k] for k in ('hits','lost','taken','correct'))
        elif r['permille']!='-1':
            assert int(r['taken'])==int(r['tokens'])*int(r['permille'])//1000
    for stage,field in [(198,'dataset'),(199,'mode')]:
        lookup(stage,'seed method '+field+' order step')
        same = {}
        for r in data[stage]:
            key = r['seed'],r['method'],r[field]
            result = tuple(r[k] for k in (['flips','hits','correct'] if stage==198 else ['changed']))
            assert same.setdefault(key,result)==result
            assert 12*int(r['live'])<=int(r['macs'])<=434*12*int(r['tokens'])
            if r.get('mode')=='tie':
                assert int(r['macs'])==434*12 and int(r['changed'])==0
    lane = lookup(200,'mode method route')
    mac = lookup(201,'mode method route')
    for (mode,method,route),r in {**lane,**mac}.items():
        delay = int(mode[-1]) if mode[-1].isdigit() else 0
        ref = lane[mode[:-1] if delay else mode,method,route]
        assert float(r['MHz'])>0 and int(r['cells'])>0
        assert int(r['tie'])==434*(13+delay)
        assert r['rejected']==ref['rejected']
        for field in ('text','negated'):
            assert int(r[field])==int(ref[field])+delay*434*24
            assert int(r[field])<=int(r['tie'])*24
            if mode.startswith('full'):
                assert int(r[field])==int(r['tie'])*24 and int(r['rejected'])==0
            if mode=='add':
                assert r[field]==lane['compare',method,route][field]
            if mode=='coarse':
                assert int(r[field])>=int(lane['compare',method,route][field])
    resident = {i:lookup(i,'mode method route') for i in range(202,206)}
    for stage,table in resident.items():
        for (mode,method,route),r in table.items():
            ref = mac['full2' if mode=='full' else 'compare2',method,route]
            setup = 12 if mode=='full' else 14
            assert 0<int(r['ram'])<=32 and float(r['MHz'])>0
            assert int(r['tie'])==int(ref['tie'])+setup
            assert int(r['rejected'])<=int(ref['rejected'])
            for field in ('text','negated'):
                minimum = int(ref[field])+24*setup
                assert minimum<=int(r[field])<=24*int(r['tie'])
                if stage<=203:
                    assert int(r[field])==minimum and r['rejected']==ref['rejected']
            if stage==205:
                separate = table['high15',method,route]
                for field in ('text','negated','tie','rejected'):
                    assert r[field]==separate[field]
                for field in ('text','negated'):
                    assert int(resident[204]['high16',method,route][field])<=int(r[field])<=int(resident[204]['high12',method,route][field])
    circuits = {i:lookup(i,'method route') for i in range(206,209)}
    for stage,table in circuits.items():
        for (method,route),r in table.items():
            assert int(r['vectors'])==51 and float(r['MHz'])>0 and 0<int(r['ram'])<=32
            if stage==206:
                assert int(r['cycles'])==399 and int(r['mult'])*96*127**2<2**32
                continue
            bank = resident[205]['high15_packed',method,route]
            assert r['changed']==circuits[207][method,route]['changed']
            assert int(r['tie'])==3336+434*15
            for field in ('text','negated'):
                expected = 24*9846 if stage==208 else int(bank[field])+24*(3336-14)
                assert int(r[field])==expected
    hist = lookup(209,'method dataset lower')
    reference = lookup(198,'seed method dataset order step')
    for method in ('svd','direct'):
        for dataset in ('stage124','stage112'):
            bins = [hist[method,dataset,str(k)] for k in range(4600,9900,100)]
            for r in bins:
                n,lo = int(r['tokens']),int(r['lower'])
                assert n*lo<=int(r['cycles'])<=n*(lo+99)
            ref = reference['117',method,dataset,'natural','1']
            for field in ('tokens','correct','flips','hits'):
                assert sum(int(r[field]) for r in bins)==int(ref[field])
            assert sum(int(r['baseline']) for r in bins)==sum(int(r['correct']) for r in data[189]
                if (r['seed'],r['dataset'],r['budget'],r['factor'])==('117',dataset,'128','4'))
    compressed = lookup(210,'seed dataset method policy')
    for stage in (210,212,213):
        for key,r in lookup(stage,'seed dataset method '+('percent' if stage==213 else 'policy')).items():
            seed,d,method,variant = key
            ref = reference[seed,method,d,'natural','1']
            assert int(r['correct'])==int(r['baseline'])+int(r['hits'])-int(r['lost'])
            assert int(r['hits'])+int(r['lost'])<=int(r['taken'])<=int(r.get('calls',r['tokens']))
            assert r['tokens']==ref['tokens'] and r['baseline']==compressed[seed,d,method,'byte']['baseline']
            if variant=='byte':
                assert r['taken']==ref['flips'] and int(r['flips'])==0
                assert r['hits']==ref['hits'] and r['correct']==ref['correct']
            if stage==212:
                assert 0<=float(r['ratio'])<=1
            if stage==213 and variant=='100':
                assert r['calls']==r['tokens']
                for col in ('taken','hits','lost','correct'):
                    assert r[col]==compressed[seed,d,method,'lut4'][col]
    for (method,route,policy),r in lookup(211,'method route policy').items():
        assert r['vectors']=='51' and int(r['tie'])==9846
        assert 0<float(r['MHz']) and 0<int(r['ram'])<int(circuits[207][method,route]['ram'])
        assert all(24*5072<=int(r[k])<=24*9846 for k in ('text','negated'))
    for (seed,d,bits,mode),r in lookup(214,'seed dataset bits mode').items():
        assert int(r['correct'])==int(r['baseline'])+int(r['hits'])-int(r['lost'])
        if mode=='frozen':
            ref = compressed[seed,d,'direct','lut'+bits]
            assert all(r[k]==ref[k] for k in ('tokens','baseline','hits','lost','correct','taken'))
    history = lookup(215,'seed dataset context entries confirm')
    for (seed,d,k,size,confirm),r in history.items():
        assert r['baseline']==compressed[seed,d,'direct','byte']['baseline']
        assert int(r['correct'])==int(r['baseline'])+int(r['hits'])-int(r['lost'])
        assert int(r['bank_hits'])<=int(r['hits'])<=int(r['taken'])<=int(r['matches'])
        assert int(r['matches'])<=int(history[seed,d,k,size,'0']['matches'])
    for (d,route),r in lookup(216,'dataset route').items():
        assert r['ram']=='2' and float(r['MHz'])>0
        for seed in ('116','117','118'):
            ref = history[seed,d,'2','256','0']
            assert r['hits']==ref['matches'] and r['tokens']==ref['tokens']
    for (mode,route),r in lookup(217,'mode route').items():
        assert r['tokens']=='95' and int(r['ram'])<=32 and float(r['MHz'])>0
        assert int(r['cycles'])>=95*3336
        if mode=='base':
            assert int(r['cycles'])==95*3336
    control = lookup(218,'seed dataset mode rule')
    for (seed,d,mode,rule),r in control.items():
        orig = control[seed,d,mode,'none']
        assert int(r['correct'])==int(orig['correct'])+int(r['gained'])-int(r['lost'])
        if mode=='base' and rule in ('cache','confirm'):
            ref = history[seed,d,'2','256',str(int(rule=='confirm'))]
            assert r['correct']==ref['correct'] and r['bank_hits']==ref['bank_hits']
        if mode=='direct' and rule=='none':
            assert r['correct']==compressed[seed,d,'direct','lut4']['correct']
    for stage,probe in [(219,3),(222,4)]:
        for r in lookup(stage,'route').values():
            n = int(r['tokens'])
            assert n==285 and 0<int(r['ram'])<=32 and float(r['MHz'])>0
            assert int(r['cycles'])==probe*n+3336*(n-int(r['matches']))
    tiers = lookup(220,'seed dataset layout ways policy')
    for (seed,d,layout,ways,policy),r in tiers.items():
        assert sum(int(t.split('x')[1]) for t in layout.split('-'))==256
        ref = history[seed,d,'2','256','0']
        assert int(r['correct'])==int(r['baseline'])+int(r['hits'])-int(r['lost'])
        assert r['baseline']==ref['baseline'] and r['tokens']==ref['tokens']
        if layout=='2x256' and ways=='1':
            assert all(r[k]==ref[k] for k in ('matches','hits','lost','correct','bank_hits'))
    for (d,route),r in lookup(221,'dataset route').items():
        assert r['ram']=='5' and float(r['MHz'])>0
        for seed in ('116','117','118'):
            ref = tiers[seed,d,'3x128-2x128','2','fifo']
            assert r['tokens']==ref['tokens'] and r['hits']==ref['matches']
    for (seed,mode,key),r in lookup(223,'seed mode input').items():
        assert 0<=int(r['prefix'])<=int(r['correct'])<=32
        assert 0<=int(r['overrides'])<=int(r['hits'])<=32
        assert 1<=int(r['unique'])<=32 and 0<=int(r['repeat4'])<=28
        if mode=='base':
            assert int(r['hits'])==0
        if mode=='cap2':
            assert int(r['hits'])<=22
    first = lookup(223,'seed mode input')
    rollout = lookup(224,'seed mode input window')
    strata = {}
    for stage in (224,226):
        for (seed,mode,k,w),r in lookup(stage,'seed mode input window').items():
            assert 0<=int(r['uses'])<=int(r['matches'])<=32
            assert 0<=int(r['prefix'])<=int(r['correct'])<=32
            if mode in ('both2','both3','both4','cap3'):
                assert int(r['repeat4'])==0
            if w=='0' and mode in ('base','tiers','cap2'):
                ref = first[seed,mode,k]
                assert all(r[col]==ref[col] for col in ('correct','prefix','unique','repeat4','longest_run'))
                assert r['uses']==ref['hits'] and r['changes']==ref['overrides']
            base = rollout[seed,'base',k,w]
            key = mode,'first' if w=='0' else 'later','code' if k.endswith('.py') else 'readme'
            n,delta = strata.get(key,(0,0))
            strata[key] = n+1,delta+int(r['correct'])-int(base['correct'])
    for key,r in lookup(228,'mode position genre').items():
        assert strata[key]==(int(r['windows']),int(r['delta']))
        assert int(r['correct'])-int(r['baseline'])==int(r['delta'])
    fifo = lookup(221,'dataset route')
    for key,r in lookup(225,'dataset route').items():
        assert r['tokens']==fifo[key]['tokens'] and int(r['hits'])<=int(fifo[key]['hits'])
        assert r['ram']==fifo[key]['ram'] and float(r['MHz'])>0
    for r in lookup(227,'route').values():
        assert r['ram']=='0' and 0<int(r['blocked'])<int(r['checks']) and float(r['MHz'])>0
    for stage in (229,230,232):
        for (seed,mode,k,w),r in lookup(stage,'seed mode input window').items():
            assert 0<=int(r['changes'])<=int(r['uses'])<=int(r['matches'])<=32
            assert 0<=int(r['prefix'])<=int(r['correct'])<=32
            if mode=='live':
                ref = rollout[seed,'tiers',k,w]
                assert all(r[c]==ref[c] for c in r if c!='mode')
            if stage==232:
                assert int(r['uses'])<=int(mode[-1])
                if 'late' in mode and int(mode[-1])==1:
                    assert abs(int(r['correct'])-int(rollout[seed,'base',k,w]['correct']))<=1
    counters = lookup(231,'mode route')
    for r in counters.values():
        assert int(r['ram'])==5 and float(r['MHz'])>0
    observed = lookup(233,'dataset seed mode')
    for (d,seed,mode),r in observed.items():
        n,a = int(r['tokens']),int(r['accepted'])
        assert r['baseline']==observed[d,seed,'live']['baseline']
        assert int(r['correct'])==int(r['baseline'])+int(r['hits'])-int(r['lost'])
        assert int(r['cycles'])==4*n+3336*(n-a)
        assert int(r['hits'])<=int(r['cache_correct'])<=a<=n
        if mode!='live':
            for route in ('1','2','3'):
                ref = counters[mode,route]
                assert ref['n'+d[-3:]]==r['tokens']
                assert ref['accepted'+d[-3:]]==r['accepted']
                assert ref['hits'+d[-3:]]==r['cache_correct']
    for stage,control in ((234,'long'),(235,'recent')):
        policies = lookup(stage,'dataset seed mode')
        for (d,seed,mode),r in policies.items():
            ref = tiers[seed,d,'3x128-2x128','2','fifo']
            assert int(r['correct'])==int(r['baseline'])+int(r['hits'])-int(r['lost'])
            assert r['baseline']==ref['baseline']
            if mode==control:
                assert all(r[k]==ref[k] for k in ('hits','lost','correct','tokens'))
            if stage==234:
                assert int(r['long_wins'])+int(r['short_wins'])<=int(r['conflicts'])
            else:
                assert int(r['accepted'])==int(ref['matches'])-(int(r['second']) if mode=='unique' else 0)
    runs = lookup(236,'seed mode input window')
    for group,control,reference,other in ((runs,'recent',rollout,'tiers'),
            (lookup(239,'seed mode input window'),'fallback',runs,'unique')):
        for (seed,mode,key,w),r in group.items():
            assert 0<=int(r['changes'])<=int(r['uses'])<=int(r['matches'])<=32
            if mode==control:
                ref = reference[seed,other,key,w]
                assert all(r[k]==ref[k] for k in r if k!='mode')
    for (d,route),r in lookup(237,'dataset route').items():
        assert r['hits']==policies[d,'117','frequent']['accepted']
    for r in data[238]:
        assert int(r['cycles'])==4*int(r['tokens'])+3336*int(r['misses'])+408*int(r['pairs'])
    runs = {n:lookup(n,'seed mode input window') for n in range(239,243)}
    for n,mode,previous,control in [(240,'normal',239,'minimum'),
                                     (241,'0',240,'normal'),(241,'32',240,'readonly')]:
        for (seed,m,key,w),r in runs[n].items():
            if m==mode:
                ref = runs[previous][seed,control,key,w]
                assert all(r[k]==ref[k] for k in r if k!='mode')
    for n,base,b in [(241,rollout,'base'),(242,runs[242],'-1')]:
        totals = {}
        for (seed,m,key,w),r in runs[n].items():
            ref = base[seed,b,key,w]
            if n==242:
                assert 228<=int(key.split('_')[0])<=239
                assert ref['uses']==ref['changes']=='0'
            for field in ('correct','prefix','repeat4'):
                for kind in ('all',key.split('_',1)[1]):
                    k = (str(n),m,kind,field)
                    totals[k] = totals.get(k,0)+int(r[field])-int(ref[field])
        for k,r in lookup(243,'stage delay source metric').items():
            if k[0]==str(n):
                assert int(r['delta'])==totals[k]
                assert float(r['low'])<=float(r['high'])
                assert int(r['positive'])+int(r['negative'])<=12
    split = lookup(244,'seed mode input window')
    mapped = lookup(245,'seed mode input window')
    for (seed,m,key,w),r in split.items():
        stage = 241 if int(key.split('_')[0])<124 else 242
        ref = runs[stage][seed,'32' if m=='none' else '0',key,w]
        if m in ('none','23'):
            assert all(r[k]==ref[k] for k in r if k!='mode')
        if m=='none':
            fifo = mapped[seed,'fifo',key,w]
            assert all(r[k]==fifo[k] for k in r if k!='mode')
    mask = lookup(246,'mode route')
    for key,r in lookup(247,'mode route').items():
        assert r['queries']==mask[key]['queries']=='61085'
        assert r['hits']==mask[key]['hits']
        assert int(r['cells'])>0 and float(r['MHz'])>0
    for k,r in lookup(248,'seed mode input window').items():
        full,pairs,single = (int(r[field]) for field in ('full','pairs','single'))
        assert full+pairs+single==32 and min(full,pairs,single)>=0
        assert single+pairs==int(mapped[k]['uses'])
        clocks = 188+3336*full+408*pairs
        assert int(r['mask_cycles'])==clocks
        assert int(r['scrub_cycles'])==clocks+(64 if k[1]=='add' else 1<<int(k[1]))
    subset = [r for r in data[248] if r['seed']=='117' and r['mode']=='8'][::64]
    assert len(subset)==11
    for r in data[249]:
        assert int(r['tokens'])==32*len(subset)
        assert 0<int(r['weak'])<int(r['full'])
        for k in ('full','pairs','scrub_cycles'):
            assert sum(int(row[k]) for row in subset)==int(r['cycles' if k=='scrub_cycles' else k])
    for (seed,m,key,w),r in lookup(250,'seed mode input window').items():
        assert 0<=int(r['changes'])<=int(r['uses'])<=int(r['matches'])<=32
        if m=='3':
            ref = mapped[seed,'full',key,w]
            assert all(r[k]==ref[k] for k in r if k!='mode')
    prior = lookup(250,'seed mode input window')
    for stage,control,other in ((251,'32_1','32'),(252,'n62','6_2')):
        current = lookup(stage,'seed mode input window')
        for (seed,m,key,w),r in current.items():
            assert 0<=int(r['changes'])<=int(r['uses'])<=int(r['matches'])<=32
            if m==control:
                ref = prior[seed,other,key,w]
                assert all(r[k]==ref[k] for k in r if k!='mode')
        prior = current
    for (_,_,_,mode),r in lookup(254,'group source window mode').items():
        assert 0<=int(r['path_diff'])<=int(r['decision_diff'])<=int(r['state_diff'])<=int(r['clipped'])<=32
        if mode=='n62':
            assert int(r['clipped'])==0
    parallel = lookup(253,'depth route')
    shared = lookup(255,'depth route')
    for key,r in lookup(256,'depth route').items():
        for field in ('queries','hits','pairs'):
            assert r[field]==parallel[key][field]==shared[key][field]
        assert int(r['queries'])==643*32
        assert 0<=int(r['replays'])<=int(shared[key]['replays'])<=int(r['hits'])
        if key[0]=='2':
            assert r['replays']=='0'
    spaced = lookup(257,'seed mode input window')
    quorum = lookup(251,'seed mode input window')
    for (seed,m,key,w),r in spaced.items():
        if m in ('6_1','32_1'):
            ref = quorum[seed,m.split('_')[0]+'_2',key,w]
            assert all(r[k]==ref[k] for k in r if k!='mode')
    for (seed,d,key,w),r in lookup(258,'seed depth input window').items():
        assert int(r['token_diff'])==0 and 0<=int(r['path_diff'])<=32
        for p,suffix in (('','_1'),('ctx_','_context')):
            full,pair,single = [int(r[p+k]) for k in ('full','pair','single')]
            assert min(full,pair,single)>=0 and full+pair+single==32
            assert int(spaced[seed,d+suffix,key,w]['uses'])==pair+single
    for (seed,m,key,w),r in lookup(259,'seed mode input window').items():
        if m.startswith('all_'):
            ref = spaced[seed,m.replace('all_','6_'),key,w]
            assert all(r[k]==ref[k] for k in r if k!='mode')
    for (_,route),r in lookup(260,'mode route').items():
        ref = parallel['6',route]
        assert r['queries']==ref['queries'] and r['hits']==ref['hits']
        assert 0<int(r['pairs'])<=int(r['hits'])
    for r in lookup(261,'seed depth input window').values():
        first,diff = int(r['first_diff']),int(r['token_diff'])
        assert 0<=first<=32 and 0<=diff<=32-first and (first==32)==(diff==0)
        assert abs(int(r['correct'])-int(r['ctx_correct']))<=diff
    events = lookup(262,'seed dataset mode')
    for stage in (262,263):
        for (seed,d,m),r in lookup(stage,'seed dataset mode').items():
            base = events[seed,d,'dense']
            t = int(base['tokens'])
            assert r['tokens']==base['tokens'] and t in (30305,30780)
            assert abs(int(r['correct'])-int(base['correct']))<=int(r['flips'])<=t
            assert 24*(t//95)<=int(r['writes'])<=24*t
            if m in ('dense','0'):
                assert r['flips']==r['max_error']=='0'
            else:
                assert int(r['max_error'])<=int(m.split('_')[-1])
            if stage==263:
                assert int(r['scans'])<=int(r['writes'])<=24*int(r['scans'])
                assert int(r['writes'])<=int(r['lanes'])<=4*int(r['writes'])
                if m.startswith('4_') or m=='dense':
                    ref = events[seed,d,m.split('_')[-1]]
                    assert all(r[k]==ref[k] for k in ref if k!='mode')
    bounds = {str(n):lookup(n,'seed dataset k bound shift') for n in (264,265)}
    for stage,group in bounds.items():
        for key,r in group.items():
            seed,d,k,kind,shift = key
            base = events[seed,d,'dense']
            assert r['correct']==base['correct'] and r['tokens']==base['tokens']
            t = int(r['tokens'])
            assert 0<=int(r['changed'])<=int(r['skips'])<=t-t//95
            if k=='1':
                assert int(r['changed'])==0
            if stage=='265' and shift=='0':
                assert r==bounds['264'][key]
    for (shift,route),r in lookup(266,'shift route').items():
        assert int(r['tokens'])==11*95 and 0<int(r['skips'])<=11*94
    budget = lookup(267,'stage seed dataset k bound shift')
    for (n,*fields),r in budget.items():
        ref = bounds[n][tuple(fields)]
        assert r['skips']==ref['skips'] and r['tokens']==ref['tokens']
        assert int(r['projected_words'])==sum(int(r[k]) for k in ('full_words','candidate_words','bound_words'))
    plans = lookup(268,'seed dataset plan')
    for (seed,d,plan),r in plans.items():
        last = plan.split('-')[-1]
        assert r['skips']==plans[seed,d,last]['skips']
        assert int(r['words'])==(int(r['tokens'])-int(r['skips']))*2944+8*int(r['candidates'])
        if plan=='32':
            assert r['words']==budget['264',seed,d,'32','independent','0']['projected_words']
    banked = lookup(269,'seed dataset k layout')
    for n in (269,270,271,273):
        for (seed,d,k,m),r in lookup(n,'seed dataset k layout').items():
            t = int(r['tokens'])
            skips = int(r['skips'])
            assert t==int(events[seed,d,'dense']['tokens'])
            assert 0<=skips<=skips+int(r['absent'])<=t-t//95
            assert int(r['words'])==(t-skips)*2944+(t-t//95)*8*int(k)
            if n==269 and m=='global':
                ref = bounds['264'][seed,d,k,'independent','0'] if k=='16' else plans[seed,d,k]
                assert r['skips']==ref['skips']
            if (n==270 and m=='1') or (n==273 and m.endswith('_0')):
                ref = banked[seed,d,k,'low']
                assert all(r[f]==ref[f] for f in ('skips','absent','words'))
    for n,field in ((272,'layout'),(274,'layout'),(275,'ways')):
        for r in lookup(n,field+' route').values():
            assert int(r['scores'])==2048*int(r['frames'])==147456
            assert int(r['winners'])==32*int(r['frames'])
            assert float(r['MHz'])>0 and int(r['ram'])>0
    local = lookup(270,'seed dataset k layout')
    placed = lookup(271,'seed dataset k layout')
    for (seed,d,k,m),r in lookup(276,'seed dataset k layout').items():
        w,policy = m.split('_')
        if policy=='low' or w=='1':
            ref = local[seed,d,k,w] if policy=='low' else placed[seed,d,k,policy]
            assert all(r[f]==ref[f] for f in ('skips','absent','words'))
    for r in lookup(277,'ways route').values():
        assert int(r['scores'])==2048*int(r['frames'])==147456
        assert int(r['winners'])==32*int(r['frames'])
        assert float(r['MHz'])>0 and int(r['ram'])==0
    ranks = lookup(278,'seed dataset ways first_rank')
    totals = {}
    for (seed,d,w,j),r in ranks.items():
        assert 0<=int(j)<=int(w) and int(r['positions'])>=0
        if j!='0':
            continue
        skipped = sum(int(ranks[seed,d,w,str(i)]['positions']) for i in range(1,int(w)+1))
        t = int(events[seed,d,'dense']['tokens'])
        assert skipped+int(r['positions'])==t-t//95
        if int(w)<=8:
            assert skipped==int(local[seed,d,'32',w]['skips'])
        if w=='32':
            assert skipped==int(plans[seed,d,'32']['skips'])
        if d=='newer':
            totals[w] = totals.get(w,0)+skipped
    schedules = lookup(279,'ways delay policy')
    for (w,delay,policy),r in schedules.items():
        assert int(r['skips'])==totals[w]
        assert r['plan'].split('-')[-1]==w
        assert int(r['cost'])==(int(r['tokens'])-totals[w])*2944+8*int(r['candidates'])+int(delay)*int(r['checks'])
    compressed = lookup(280,'seed ways shift')
    for (seed,w,shift),r in compressed.items():
        assert int(r['bits'])==84-3*int(shift)
        assert int(r['skips'])==int(r['tokens'])//95*94-int(ranks[seed,'newer',w,'0']['positions'])
        assert int(r['cost'])==(int(r['tokens'])-int(r['skips']))*2944+8*int(r['candidates'])+5*int(r['checks'])
        if seed=='116' and shift=='0':
            for field in ('tokens','skips','candidates','checks','cost'):
                assert sum(int(compressed[s,w,shift][field]) for s in ('116','117','118'))==int(schedules[w,'5','fit'][field])
    traces = {stage:lookup(stage,'seed mode input window') for stage in (281,282)}
    base_traces = {stage:lookup(stage,'seed mode input window') for stage in (224,242)}
    for n,group in traces.items():
        for key,r in group.items():
            seed,m,source,w = key
            hist = [int(r[k]) for k in ('r3','r11','r19','r32','failed')]
            assert min(hist)>=0 and sum(hist)==31
            cost = sum(a*(8*b+5*c) for a,b,c in zip(hist,[3,11,19,32,32],[1,2,3,4,4]))
            assert int(r['cost'])==cost+2944*(1+hist[-1])
            if n==282 and m=='greedy':
                ref = traces[281][key]
                assert all(r[k]==ref[k] for k in ref)
                stage,base = (224,'base') if int(source.split('_')[0])<124 else (242,'-1')
                prev = base_traces[stage][seed,base,source,w]
                assert r['correct']==prev['correct'] and r['repeat4']==prev['repeat4']
            if m in ('full3','full4'):
                assert r['repeat4']=='0'
    aggregates = {}
    for n in (283,284):
        for key,r in lookup(n,'seed mode input window policy').items():
            seed,m,source,w,p = key
            skips,tries,checks,candidates,cost = [int(r[f]) for f in ('skips','tries','checks','candidates','cost')]
            assert 0<=int(r['rescued'])<=skips<=31<=tries<=int(r['bounds'])<=124
            assert tries<=checks<=4*tries and 3*tries<=candidates<=32*tries
            assert cost==(32-skips)*2944+8*candidates+5*checks
            if p in ('recent','last4'):
                ref = traces[282 if m=='full3' else 281][key[:4]]
                assert cost==int(ref['cost']) and skips==31-int(ref['failed'])
            totals = aggregates.setdefault((str(n),m,p),[0,0,0])
            totals[0] += cost
            totals[1] += 32-skips
            totals[2] += int(r['bounds'])-31
    for r in lookup(285,'mode route').values():
        assert int(r['queries'])==12*95 and int(r['inserts'])==12*23
    for key,r in lookup(286,'stage mode policy').items():
        score_cost,scans,extra = aggregates[key]
        assert int(r['scoring'])==score_cost and int(r['scans'])==scans and int(r['extra_bounds'])==extra
        overhead = 386*extra+(97*(31*1929+scans) if key[2] in ('byte4','sign4') else 0)
        assert int(r['serial'])==score_cost+overhead
    signatures = lookup(287,'seed mode input window policy')
    full_sign = lookup(284,'seed mode input window policy')
    traffic = {}
    for stage in (287,288,291):
        tests = signatures if stage==287 else lookup(stage,'seed mode input window policy')
        for key,r in tests.items():
            seed,m,source,w,p = key
            skips,tries,checks,candidates,cost = [int(r[f]) for f in ('skips','tries','checks','candidates','cost')]
            assert r['rescued']=='0' and r['bounds']=='31' and 0<=skips<=tries==31
            assert tries<=checks<=4*tries and 3*tries<=candidates<=32*tries
            assert cost==(32-skips)*2944+8*candidates+5*checks
            if p=='stride96' or p.endswith('_sign'):
                ref = full_sign[seed,m,source,w,'sign4'] if stage==287 else signatures[seed,m,source,w,p.split('_')[0]]
                assert all(r[k]==ref[k] for k in r if k!='policy')
            if stage!=291:
                group = 'earlier' if int(source.split('_')[0])<124 else 'newer'
                agg = traffic.setdefault((group,m,p),[0,0,0])
                agg[0] += 1
                agg[1] += skips
                agg[2] += cost
    for (width,route),r in lookup(289,'width route').items():
        assert int(r['cycles'])==int(width)//8+1
        assert r['queries']=='1140' and r['inserts']=='276'
    for key,r in lookup(290,'dataset mode policy').items():
        n,skips,cost = traffic[key]
        assert [int(r[f]) for f in ('windows','skips','scoring')]==[n,skips,cost]
        assert int(r['total'])==cost+(63*n-skips)*(int(r['width'])//8+1)
        assert int(r['baseline'])==32*n*2944
    for (mode,route),r in lookup(292,'mode route').items():
        width = int(mode.split('_')[0])
        assert int(r['cycles'])==width//8+1 and int(r['beats'])==width*64
        assert int(r['queries'])==403
    fields = 'seed mode input window policy'
    previous = lookup(291,fields)
    sliced = lookup(293,fields)
    for stage in (293,295,298,301,305,307,313,318,323,329,333):
        for key,r in lookup(stage,fields).items():
            p = key[-1]
            assert r['bounds']==r['tries']=='31' and r['rescued']=='0'
            skips = int(r['skips'])
            assert 0<=skips<=31
            assert int(r['cost'])==(32-skips)*2944+8*int(r['candidates'])+5*int(r['checks'])
            if stage==293 and p in ('zero','exact'):
                control = 'stride32_'+('median' if p=='exact' else 'zero')
                assert r==dict(previous[key[:-1]+(control,)],policy=p)
            if stage==295 and p in ('identity','ordered'):
                assert r==dict(sliced[key[:-1]+('exact',)],policy=p)
    with (root/'stage295/layout.csv').open() as f:
        layout = list(csv.DictReader(f))
    assert len(layout)==256
    for p in {r['policy'] for r in data[295]}:
        group = [r for r in layout if r['policy']==p]
        assert sorted(int(r['channel']) for r in group)==list(range(0,96,3))
        assert [8*int(r['beat'])+int(r['lane']) for r in group]==list(range(32))
        if p not in ('identity','ordered'):
            cuts = [r['cut'] for r in group]
            assert cuts==cuts[:8]*4
    for stage in (294,296,297,299,302,303,304,308,314,319,324,328,332):
        for (mode,route),r in lookup(stage,'mode route').items():
            assert (r['beats'],r['queries'],r['cycles'],r['ram'])==('2048','403','5','0')
            assert float(r['MHz'])>0 and int(r['cells'])>0
    for (mode,control,metric),r in lookup(300,'mode control metric').items():
        field,scale = {'skip_pp':('skips',100),'words_saved':('cost',-1)}[metric]
        def total(policy):
            return sum(int(x[field]) for x in data[298] if x['mode']==mode and x['policy']==policy)
        delta = scale*(total('floor4')-total(control))/36768
        assert abs(delta-float(r['delta']))<1e-10
        assert float(r['lo'])<=delta<=float(r['hi']) and 0<=int(r['positive_stages'])<=12
    with (root/'stage301/layout.csv').open() as f:
        mixed = list(csv.DictReader(f))
    assert len(mixed)==320
    levels = {}
    for p in {r['policy'] for r in data[301]}:
        group = [r for r in mixed if r['policy']==p]
        assert [int(r['channel']) for r in group]==list(range(0,96,3))
        widths = [int(r['width']) for r in group]
        assert sorted(widths)==([3]*32 if p.endswith('3') else [2]*16+[4]*16)
        if p.endswith('lane'):
            assert widths==widths[:8]*4
        levels[p] = [int(r['cut']) for r in group]
        assert all(-128<=c<128 and c%(1<<(8-w))==0 for w,c in zip(widths,levels[p]))
    assert set(levels)=={r['mode'] for r in data[302]}
    with (root/'stage291/medians.csv').open() as f:
        levels['exact'] = [int(r['threshold']) for r in csv.DictReader(f)][::3]
    levels['floor4'] = [v//16*16 for v in levels['exact']]
    with (root/'stage303/layout.csv').open() as f:
        packing = list(csv.DictReader(f))
    assert len(packing)==384
    assert lookup(303,'mode route').keys()==lookup(304,'mode route').keys()
    for m in {r['mode'] for r in data[303]}:
        group = [r for r in packing if r['mode']==m]
        assert [int(r['beat'])*8+int(r['lane']) for r in group]==list(range(32))
        assert sorted(int(r['channel']) for r in group)==list(range(0,96,3))
        for r in group:
            j = int(r['channel'])//3
            assert j//8==int(r['beat']) and int(r['cut'])==levels[m.split('_')[0]][j]
    for stage,n in ((301,10),(305,12)):
        expected = {tuple(r[k] for k in fields.split()[:-1]) for r in data[298]}
        coverage = {}
        for r in data[stage]:
            coverage.setdefault(r['policy'],set()).add(tuple(r[k] for k in fields.split()[:-1]))
        assert len(coverage)==n and all(keys==expected for keys in coverage.values())
    modes = ('reference','greedy','full3')
    for i,(a,b) in enumerate(zip(data[306],data[309])):
        assert a['id']==b['id']==str(i) and a['group']==b['group'] and a['mask']==b['mask']
        assert 0<int(a['mask'])<2**32 and int(a['mask']).bit_count()==16
        for r,n in ((a,64),(b,321)):
            assert all(0<=int(r[m])<=31*n for m in modes)
            assert sum(int(r[m]) for m in modes)==int(r['total'])
    assert [sum(r['group']==g for r in data[306]) for g in ('start','swap','lane','random')]==[1,256,70,256]
    with (root/'stage307/chosen.csv').open() as f:
        chosen = {r['policy']:r for r in csv.DictReader(f)}
    assert set(chosen)=={'start','swap','lane','random',*modes}
    for p,r in chosen.items():
        bank = [a for a in data[306] if p in modes or a['group']==p]
        best = max(bank,key=lambda a:int(a[p if p in modes else 'total']))
        assert best['id']==r['id'] and best['mask']==r['mask']
        audit = data[309][int(r['id'])]
        for m in modes:
            subset = [a for a in data[307] if a['policy']==p and a['mode']==m and a['seed']=='116']
            assert len(subset)==321 and sum(int(a['skips']) for a in subset)==int(audit[m])
    assert {r['mode'] for r in data[308]}=={r['policy'] for r in data[307]}==set(chosen)|{'floor3','floor4','blind'}
    for (mode,control,metric),r in lookup(310,'mode control metric').items():
        field,scale = {'skip_pp':('skips',100),'words_saved':('cost',-1)}[metric]
        def pooled(policy):
            return sum(int(a[field]) for a in data[307] if a['mode']==mode and a['policy']==policy)
        delta = scale*(pooled('lane')-pooled(control))/30816
        assert abs(delta-float(r['delta']))<1e-10
        assert float(r['lo'])<=delta<=float(r['hi']) and 0<=int(r['positive_stages'])<=13
    walks = lookup(311,'method seed step')
    budgets = lookup(312,'method seed budget')
    for method in ('random','greedy','anneal','reheat'):
        for seed in map(str,range(12)):
            value = best = -1
            for t in range(97):
                key = (method,seed,str(t))
                r = walks[key]
                mask = int(r['mask'])
                score = int(r['total'])
                assert 0<mask<2**32 and mask.bit_count()==16
                assert sum(int(r[m]) for m in modes)==score
                if not t:
                    assert r['mask']==walks['random',seed,'0']['mask']
                elif method!='random':
                    assert (mask^current).bit_count()==2
                temp = float(r['temperature'])
                accepted = score>=value or (temp>0 and float(r['draw'])<math.exp((score-value)/temp))
                assert int(r['accept'])==int(accepted)
                if accepted:
                    current,value = mask,score
                if score>best:
                    best,winner = score,r
                assert best==int(r['best'])
                if t in (0,16,32,64,96):
                    b = budgets[key]
                    assert b['mask']==winner['mask'] and b['step']==winner['step']
                    assert best==int(b['calibration']) and sum(int(b[m]) for m in modes)==int(b['total'])
    with (root/'stage313/chosen.csv').open() as f:
        chosen = list(csv.DictReader(f))
    assert len(chosen)==4
    for r in chosen:
        top = max((a for a in data[311] if a['method']==r['method']),key=lambda a:int(a['total']))
        assert all(top[k]==v for k,v in r.items())
    assert {r['mode'] for r in data[314]}=={r['policy'] for r in data[313]}
    lane_train = {r['mask']:r for r in data[306] if r['group']=='lane'}
    lane_test = {r['mask']:r for r in data[309] if r['group']=='lane'}
    for (metric,start),r in lookup(315,'metric start').items():
        assert r['score']==lane_train[start][metric] and r['end_score']==lane_train[r['end']][metric]
        assert r['test_start']==lane_test[start][metric] and r['test_end']==lane_test[r['end']][metric]
        assert int(r['target'])==max(int(a[metric]) for a in lane_train.values())
        assert r['end_score']==r['target'] and r['barrier']==r['end_barrier']=='0'
    passes = lookup(316,'method seed step')
    transfer = lookup(317,'method seed budget')
    for method in ('walk','lock','rollback','both','hill'):
        for seed in map(str,range(12)):
            current = int(walks['greedy',seed,'0']['mask'])
            value = best = prefix = -1
            locked = 0
            for t in range(25):
                steps = range(4*t-3,4*t+1) if t else [0]
                block = [passes[method,seed,str(i)] for i in steps]
                assert len({r['mask'] for r in block})==len(block)
                for row in block:
                    assert int(row['round'])==t and int(row['before'])==current
                    mask = int(row['mask'])
                    assert 0<mask<2**32 and mask.bit_count()==16
                    assert (mask^current).bit_count()==(2 if t else 0) and not (mask^current)&locked
                    assert int(row['total'])==sum(int(row[m]) for m in modes)
                winner = max(block,key=lambda r:int(r['total']))
                assert [r for r in block if r['selected']=='1']==[winner]
                score = int(winner['total'])
                if method!='hill' or score>=value:
                    if method in ('lock','both'):
                        locked |= current^int(winner['mask'])
                    current,value = int(winner['mask']),score
                if value>prefix:
                    prefix,prefix_mask = value,current
                if t%8==0:
                    if method in ('rollback','both'):
                        current,value = prefix_mask,prefix
                    prefix,prefix_mask,locked = value,current,0
                assert all(int(r['after'])==current for r in block)
                if score>best:
                    best,top = score,winner
                if t in (0,4,8,16,24):
                    b = transfer[method,seed,str(4*t)]
                    assert b['mask']==top['mask'] and b['step']==top['step']
                    assert int(b['calibration'])==best and sum(int(b[m]) for m in modes)==int(b['total'])
    with (root/'stage318/chosen.csv').open() as f:
        chosen = list(csv.DictReader(f))
    assert len(chosen)==5
    for r in chosen:
        top = max((a for a in data[316] if a['method']==r['method']),key=lambda a:int(a['total']))
        assert all(top[k]==v for k,v in r.items())
    assert {r['mode'] for r in data[319]}=={r['policy'] for r in data[318]}
    for (budget,metric,effect),r in lookup(320,'budget metric effect').items():
        assert sum(int(r[k]) for k in ('wins','ties','losses'))==12
        assert float(r['lo'])<=float(r['mean'])<=float(r['hi'])
        def avg(m):
            return sum(int(transfer[m,str(s),budget][metric]) for s in range(12))/12
        a,b,c,d,h = map(avg,('walk','lock','rollback','both','hill'))
        contrast = {'locking':(b-a+d-c)/2,'rollback':(c-a+d-b)/2,'interaction':d-c-b+a,
                    'both_vs_hill':d-h,'both_vs_walk':d-a}
        assert abs(float(r['mean'])-contrast[effect])<1e-9
    with (root/'stage321/groups.csv').open() as f:
        groups = list(csv.DictReader(f))
    assert len(groups)==1152
    partitions = {}
    for r in groups:
        key = r['method'],r['seed'],int(r['width'])
        parts = partitions.setdefault(key,[])
        assert int(r['group'])==len(parts)
        parts.append(int(r['mask']))
    for (method,seed,width),parts in partitions.items():
        assert len(parts)*width==32 and sum(parts)==2**32-1
        initial = int(walks['greedy',seed,'0']['mask'])
        seen = 0
        for g in parts:
            assert g.bit_count()==width and not g&seen and g&initial in (0,g)
            seen |= g
            if width==4:
                assert sum(p for p in partitions[method,seed,2] if p&g)==g
    base = lookup(321,'method seed step')
    for stage,methods in ((321,('hill','shuffle','adjacent','similar','distant')),
                          (325,[m+str(n) for m in ('similar','distant') for n in (1,2,4,8)])):
        runs = lookup(stage,'method seed step')
        held = lookup(stage+1,'method seed budget')
        for method in methods:
            group,span = (method,8) if stage==321 else (method[:-1],int(method[-1]))
            for seed in map(str,range(12)):
                current = int(walks['greedy',seed,'0']['mask'])
                value = best = -1
                for t in range(25):
                    steps = range(4*t-3,4*t+1) if t else [0]
                    block = [runs[method,seed,str(i)] for i in steps]
                    width = 1 if group=='hill' or t>2*span else 4 if t<=span else 2
                    assert len({r['mask'] for r in block})==len(block)
                    for r in block:
                        assert int(r['round'])==t and int(r['before'])==current
                        mask = int(r['mask'])
                        assert 0<mask<2**32 and mask.bit_count()==16
                        assert (mask^current).bit_count()==(2*width if t else 0)
                        if width>1:
                            assert all(mask&g in (0,g) for g in partitions[group,seed,width])
                        assert int(r['total'])==sum(int(r[m]) for m in modes)
                        if group=='hill':
                            assert r==passes[group,seed,r['step']]
                        if stage==325 and span==8:
                            assert r==dict(base[group,seed,r['step']],method=method)
                    winner = max(block,key=lambda r:int(r['total']))
                    assert [r for r in block if r['selected']=='1']==[winner]
                    score = int(winner['total'])
                    if score>=value:
                        current,value = int(winner['mask']),score
                    assert all(int(r['after'])==current for r in block)
                    if score>best:
                        best,top = score,winner
                    if t in (0,4,8,16,24):
                        b = held[method,seed,str(4*t)]
                        assert b['mask']==top['mask'] and b['step']==top['step']
                        assert int(b['calibration'])==best and sum(int(b[m]) for m in modes)==int(b['total'])
                        if group=='hill':
                            assert b==transfer[group,seed,str(4*t)]
    with (root/'stage323/chosen.csv').open() as f:
        chosen = list(csv.DictReader(f))
    assert len(chosen)==5
    for r in chosen:
        top = max((a for a in data[321] if a['method']==r['method']),key=lambda a:int(a['total']))
        assert all(top[k]==v for k,v in r.items())
    assert {r['mode'] for r in data[324]}=={r['policy'] for r in data[323]}
    for a,b in zip(data[306],data[327]):
        assert all(b[k]==v for k,v in a.items())
        assert int(b['pressure'])==int(b['data'])+int(b['address'])
    for stage in (327,331):
        score = -1
        for r in sorted(data[stage],key=lambda a:(int(a['pressure']),-int(a['total']))):
            assert int(r['front'])==int(int(r['total'])>score)
            score = max(score,int(r['total']))
    merged = {}
    for stage in (306,311,316,321,325):
        for i,r in enumerate(data[stage]):
            a = merged.setdefault(r['mask'],(stage,i,r['total']))
            assert a[2]==r['total']
    assert len(merged)==len(lookup(331,'mask'))
    for r in data[331]:
        assert merged[r['mask']]==(int(r['stage']),int(r['index']),r['total'])
    for stage in (328,332):
        assert {r['mode'] for r in data[stage]}=={r['policy'] for r in data[stage+1]}
        assert all(int(r['wires'])>0 for r in data[stage])
    assert {r['mode'] for r in data[332]}=={r['pressure'] for r in data[331] if r['front']=='1'}
    for (key,),r in lookup(330,'id').items():
        runs = [a for a in data[328] if a['mode']==key]
        assert len(runs)==3 and {a['cells'] for a in runs}=={r['cells']}
        assert sorted(int(a['wires']) for a in runs)[1]==int(r['wires'])
        assert sorted(float(a['MHz']) for a in runs)[1]==float(r['MHz'])
        assert r['pressure']==data[327][int(key)]['pressure']
        for k in ('skips','cost'):
            assert int(r[k])==sum(int(a[k]) for a in data[329] if a['policy']==key)
    old = lookup(328,'mode route')
    for (mode,route),r in lookup(332,'mode route').items():
        if mode=='40':
            assert r==dict(old['270',route],mode=mode)
    samples = lookup(329,fields)
    for key,r in lookup(333,fields).items():
        if key[-1]=='40':
            assert r==dict(samples[key[:-1]+('270',)],policy='40')
    original = lookup(332,'mode route')
    for stage in range(334,339):
        for (mode,route),r in lookup(stage,'mode route').items():
            assert int(route) in ((4,5,6) if stage==338 else (1,2,3))
            assert (r['beats'],r['queries'])==(('4096','720') if stage==337 else ('2048','403'))
            cycles = 5
            if stage==335 or (stage==337 and mode.startswith('rank')):
                cycles += len(mode.split('_'))
            assert int(r['cycles'])==cycles and r['ram']=='0'
            assert int(r['cells'])>0 and int(r['wires'])>0
            assert 0<float(r['routing'])<float(r['delay'])
            assert abs(float(r['delay'])*float(r['MHz'])-1000)<0.1
            assert r['source'] and r['sink']
            if stage==334 and mode=='base':
                assert all(k=='mode' or r[k]==v for k,v in original['40',route].items())
    proofs = lookup(339,'mode')
    assert set(proofs)=={(r['mode'],) for s in (334,336) for r in data[s]}
    for r in proofs.values():
        assert r['proved']=='1' and int(r['domain'])==4*33**4
        assert int(r['occupancies'])==4 and int(r['tuples'])==33**4
    traces = lookup(340,'seed mode input window path step')
    checks = lookup(346,'seed mode input window')
    for key,r in samples.items():
        if key[-1]!='270':
            continue
        k = key[:-1]
        audit = checks[k]
        assert audit['positions']=='32' and audit['skips']==r['skips']
        assert audit['id_errors']==audit['skip_errors']=='0'
        block = [traces[k+('full',str(i))] for i in range(32)]
        for i,a in enumerate(block):
            b = traces[k+('kv',str(i))]
            assert b==dict(a,path='kv')
            assert int(a['cost'])==2944*(1-int(a['skip']))+8*int(a['candidates'])+5*int(a['checks'])
        for field in ('cost','candidates','checks','skips'):
            assert sum(int(a['skip' if field=='skips' else field]) for a in block)==int(r[field])
    for n in (341,342,344,345):
        timed = lookup(n,'mode input window rep path')
        for key,r in timed.items():
            assert int(r['elapsed_ns'])>int(r['head_ns'])>0
            if n==341:
                assert int(r['feature_ns'])>0 and int(r['audit_ns'])>=0
                assert r['flips']=='0'
            else:
                assert r['mismatches']=='0' and int(r['scans'])+int(r['skips'])==32
                if key[-1]=='dense':
                    assert r['scans']=='32'
                else:
                    assert r['skips']==checks[('116',)+key[:3]]['skips']
    schedules = lookup(343,'mode path phase lanes clock selector')
    for key,r in schedules.items():
        assert int(r['positions'])==(11808 if key[2]=='rollout' else 11439)
        assert math.isclose(float(r['total_ns']),sum(float(r[k]) for k in
                            ('backbone_ns','projection_ns','score_ns','selector_ns')))
        if key[4]=='fixed' and key[5]=='cross':
            assert r['total_ns']==schedules[key[:-1]+('base',)]['total_ns']
    for key,r in lookup(347,'input window width step').items():
        assert int(r['width']) in (1,8,16,32,96) and 1<=int(r['step'])<=31
        assert float(r['row_error'])==0 and 0<=float(r['max_error'])<1e-4
        assert r['byte_flips']==r['winner_flip']=='0'
    for key,r in lookup(348,'mode input window rep width').items():
        assert int(r['elapsed_ns'])>int(r['head_ns'])>0 and r['flips']=='0'
    for n in (349,351):
        for key,r in lookup(n,'seed mode input window').items():
            assert r['id_flips']==r['skip_flips']==r['dense_errors']=='0'
            assert r['skips']==checks[key]['skips']
    for key,r in lookup(350,'mode input window rep path').items():
        assert int(r['elapsed_ns'])>0 and r['flips']=='0'
        assert r['skips']==(checks[('116',)+key[:3]]['skips'] if key[-1]=='skip' else '0')
    for key,r in lookup(352,'mode input window').items():
        assert r['first'] in ('torch','fused') and min(int(r[k]) for k in ('torch_ns','fused_ns'))>0
        assert 0<=int(r['flips'])<=32 and -1<=int(r['first_flip'])<32
        assert (r['flips']=='0')==(r['first_flip']=='-1')
    for key,r in lookup(353,'streams batch tile step').items():
        assert float(r['hidden_error'])==float(r['cache_error'])==0 and r['id_flips']=='0'
        assert int(r['streams']) in (1,2,4,8) and int(r['tile']) in (-1,0,16,32,48,96)
    for stage,keys in ((354,'streams batch rep tile'),(355,'streams start mode tile')):
        for key,r in lookup(stage,keys).items():
            assert int(r['elapsed_ns'])==int(r['decode_ns'])+int(r['prefill_ns'])
            assert min(int(r['decode_ns']),int(r['prefill_ns']))>0
            assert r.get('id_flips','0')==r.get('flips','0')==r.get('single_flips','0')=='0'
            if stage==355:
                n = int(r['streams'])
                assert 408<=int(r['start'])<=568-n and int(r['start'])%n==0
                assert int(r['tile']) in (-1,0,{1:48,2:32,4:96,8:32}[n])
    for key,r in lookup(356,'streams tile batch rep').items():
        assert int(r['shared_bytes'])==31*3*82944*4
        assert int(r['separate_bytes'])==int(r['streams'])*int(r['shared_bytes'])
        assert abs(int(r['first']))==int(r['tile']) and r['flips']=='0'
        assert min(int(r['separate_ns']),int(r['shared_ns']))>0
    for key,r in lookup(357,'mode rate seed policy').items():
        assert sum(n*int(r[f'b{n}']) for n in (1,2,4,8))==160
        assert 0<float(r['median_ns'])<=int(r['p95_ns'])<=int(r['max_ns'])<=int(r['finish_ns'])
        assert int(r['wait_ns'])>=0
        if r['policy']!='ready':
            width = {'one':1,'two':2,'four':4,'eight':8}[r['policy']]
            assert int(r[f'b{width}'])==160//width
    for key,r in lookup(358,'clock tile batch rep').items():
        assert key[0] in ('perf_counter_ns','thread_time_ns')
        assert int(r['separate_bytes'])==2*int(r['shared_bytes'])==2*31*3*82944*4
        assert abs(int(r['first']))==int(r['tile']) and r['flips']=='0'
        assert min(int(r['separate_ns']),int(r['shared_ns']))>0
    for stage in range(359,364):
        keys = 'rep path cpus' if stage==363 else 'streams groups mode rep path'
        for key,r in lookup(stage,keys).items():
            elapsed = int(r['elapsed_ns'])
            assert elapsed>=int(r['first_ns'])>0 and r['flips']=='0'
            assert 0<int(r['cpu_ns'])
            assert 0<=int(r['overlap_ns'])<=min(int(r['fill_ns']),int(r['decode_ns']))
            if r['path'] in ('serial','direct','ring1','cpp_direct'):
                assert int(r['overlap_ns'])==0
            if 'dual' not in r['path']:
                assert int(r['fill_ns'])+int(r['decode_ns'])-int(r['overlap_ns'])<=elapsed
            if stage==363:
                assert (r['producer']==r['consumer'])==(r['cpus']=='1')
    for (seed,mode,n,path),r in lookup(364,'seed mode streams path').items():
        assert r['windows']=='355' and int(r['padding'])==(-355)%int(n)
        assert int(r['elapsed_ns'])>=int(r['first_ns'])>0 and r['same_batch_flips']=='0'
        assert 0<=int(r['tail_flips'])<=int(r['single_flips'])<=355*32
    for n,size,trials in ((365,67,100),(369,65,64)):
        runs = {}
        for r in data[n]:
            runs.setdefault((r['load'],r['rep'],r['policy']),[]).append(r)
        assert len(runs)==trials
        for key,records in runs.items():
            assert [int(r['request']) for r in records]==list(range(size))
            groups = {}
            for r in records:
                assert r['flips']=='0'
                stamps = [int(r[k]) for k in ('arrival','launch','fill_start','fill_end','decode_start','finish')]
                assert stamps==sorted(stamps)
                groups.setdefault(int(r['group']),[]).append(r)
            assert list(groups)==list(range(len(groups)))
            for i,block in groups.items():
                a = block[0]
                assert len(block)==int(a['used'])<=int(a['width']) and int(a['width']) in (1,2,4,8)
                assert len(block)<=int(a['ready'])
                assert all(r['finish']==a['finish'] and r['launch']==a['launch'] for r in block)
                if i:
                    assert int(groups[i-1][0]['finish'])<=int(a['decode_start'])
                if i>=2:
                    assert int(groups[i-2][0]['finish'])<=int(a['launch'])
    for key,r in lookup(366,'load rep policy capacity').items():
        assert 0<=int(r['peak'])<=int(r['capacity'])
        assert 0<=int(r['delayed'])<=67
        assert max(int(r['p95_external']),int(r['p95_internal']))<=int(r['p95_total'])
    for key,r in lookup(367,'mode route').items():
        assert r['sent']==r['retired']=='2721' and r['ram']=='0'
        assert min(int(r[k]) for k in ('cells','stalls','blocked','groups'))>0 and float(r['MHz'])>0
    assert set(lookup(368,'mode case'))=={(r['mode'],k) for r in data[367] for k in ('reset','step')}
    assert all(r['verified']=='1' for r in data[368])
    def schedule(lens,width,policy):
        order=[i for i,n in enumerate(lens) if n>1]
        if policy in ('sorted','longest'):
            order.sort(key=lambda i:-lens[i])
        ends=[0]*len(lens)
        free=[0]*width
        for j,i in enumerate(order):
            if policy in ('fixed','sorted') and j%width==0:
                free=[max(free)]*width
            lane=free.index(min(free))
            free[lane]+=lens[i]-1
            ends[i]=free[lane]
        return ends

    records=lookup(370,'seed start width policy request')
    for key,r in records.items():
        assert int(r['flips'])==0
        if key[-1]=='0':
            group=[records[key[:-1]+(str(i),)] for i in range(35)]
            ends=schedule([int(x['limit']) for x in group],int(r['width']),r['policy'])
            assert ends==[int(x['finish']) for x in group]
            assert all(int(x['ticks'])==max(ends) for x in group)
    for stage in (371,372):
        trials=lookup(stage,'block profile width rep policy')
        for key,r in trials.items():
            lens=list(map(int,r['lengths'].split()))
            assert len(lens)==64 and min(lens)>=1 and max(lens)<=32
            assert r['lengths']==trials[key[:2]+('4','0','fixed')]['lengths']
            assert sum(lens)-64==int(r['steps']) and int(r['ns'])>0 and int(r['flips'])==0
            ends=schedule(lens,int(r['width']),r['policy'])
            assert ends==list(map(int,r['finishes'].split())) and max(ends)==int(r['ticks'])
        windows=lookup(373,'stage block profile width window')
        for key,r in trials.items():
            if key[-2:]!=('0','refill'):
                continue
            width=int(r['width'])
            for size in (width,width*2,width*4,64):
                x=windows[(str(stage),)+key[:3]+(str(size),)]
                assert int(x['peak_pending'])<size and int(x['wait_ticks'])>=0
                assert x['steps']==r['steps'] and int(x['ticks'])*width>=int(x['steps'])
                if size==64:
                    assert x['ticks']==r['ticks']
    pools=lookup(374,'stage profile block page budget policy')
    sources={i:lookup(i,'block profile width rep policy') for i in (371,372)}
    for key,r in pools.items():
        source=sources[int(key[0])][key[2],key[1],'8','0','refill']
        assert source['steps']==r['steps'] and source['ticks']==r['base']
        page,budget=map(int,key[3:5])
        assert 0<int(r['peak'])<=budget and int(r['peak'])%page==0
        assert 0<=int(r['slack'])<=int(r['ticks'])*budget
        assert int(r['steps'])+int(r['blocked'])<=8*int(r['ticks'])
        if budget==256:
            assert r['ticks']==r['base'] and int(r['blocked'])==0
        if page==32:
            assert r['ticks']==pools[key[:-1]+('reserve',)]['ticks']
    bank_fields='stage profile block page budget banks layout'
    sync,elastic,tags=[lookup(i,bank_fields) for i in (375,376,377)]
    assert sync.keys()==elastic.keys()==tags.keys()
    for key,r in sync.items():
        x=elastic[key]
        t=tags[key]
        pool=pools[key[:5]+('grow',)]
        assert pool['ticks']==r['ticks']==x['ticks']
        assert pool['steps']==t['writes'] and int(t['errors'])==0
        assert t['checks']==r['reads']==x['reads']
        assert r['serial']==r['cycles']==x['serial'] and r['ideal']==x['ideal']
        for row in (r,x):
            assert int(r['ideal'])<=int(row['cycles'])<=int(r['reads'])
            assert int(row['cycles'])*int(r['banks'])>=int(r['reads'])
    for stage in (378,379,380):
        fields='profile block page budget rep'
        lookup(stage,fields if stage==380 else fields+' layout')
        for r in data[stage]:
            profile=r['profile']
            source='372' if profile.isdigit() else '371'
            page,budget=r['page'],r['budget']
            pool=pools[source,profile,r['block'],page if page!='0' else '8',
                       budget if page!='0' else '256','grow']
            assert r['ticks']==pool['ticks'] and int(r['flips'])==0 and int(r['ns'])>0
            if stage==380:
                slots=64*64+int(budget) if page!='0' else 64*96
                assert int(r['payload_bytes'])==slots*1152
            else:
                assert all(r[k]==pool[k] for k in ('blocked','peak','alloc'))
                if stage==378:
                    assert int(r['diff_bits'])==0 and float(r['max_abs'])==0
    for stage in (381,382,383):
        if stage==383:
            fields='seed block cap stop rep variant'
            variants=('unlimited','indexed','simd')
        else:
            fields='seed profile block page budget rep variant'
            variants=('dense','indexed','split','paired','simd')
        trials=lookup(stage,fields)
        for key,r in trials.items():
            assert int(r['flips'])==0 and int(r['steps'])<=8*int(r['ticks'])
            assert key[-1] in variants
            for variant in variants:
                paired=trials[key[:-1]+(variant,)]
                assert paired['steps']==r['steps']
                if stage!=383 or 'unlimited' not in (key[-1],variant):
                    assert paired['ticks']==r['ticks']
            if stage==383:
                assert int(r['total_ns'])>=int(r['decode_ns'])>0
                if r['stop']=='-1':
                    assert int(r['steps'])==64*(int(r['cap'])-1)
            else:
                assert int(r['ns'])>0 and (int(r['pack_ns'])==0)==(key[-1]=='dense')
                if stage==381:
                    assert int(r['words'])==0 and float(r['max_abs'])==0
                if r['seed']=='116':
                    source='372' if r['profile']=='32' else '371'
                    pool=pools[source,r['profile'],r['block'],r['page'],r['budget'],'grow']
                    assert r['ticks']==pool['ticks'] and r['steps']==pool['steps']
    for stage in (384,385):
        trials=lookup(stage,'seed block cap stop rep policy')
        for key,r in trials.items():
            dense=trials[key[:-1]+('dense',)]
            assert r['steps']==dense['steps'] and int(r['flips'])==0
            assert int(r['ticks'])*8>=int(r['steps'])+int(r['blocked'])
            if r['policy']=='guard':
                assert int(r['budget'])==64*((int(r['cap'])+6)//8)
                assert r['ticks']==dense['ticks'] and int(r['blocked'])==0
            if stage==384:
                if r['policy'] in ('pack','dense'):
                    assert int(r['trace_words'])==0
            else:
                assert int(r['total_ns'])>=int(r['decode_ns'])>0
    for key,r in lookup(386,'seed block cap rep policy').items():
        assert int(r['ticks'])==8*(int(r['cap'])-1)
        assert int(r['total_ns'])>=int(r['pre_ns'])>0
        if key[-1]!='direct':
            assert all(int(r[k])==0 for k in ('flips','prefix_words','y_words','trace_words'))
    trials=lookup(387,'seed block cap stop rep policy')
    for key,r in trials.items():
        assert int(r['flips'])==0 and int(r['total_ns'])>=int(r['decode_ns'])>0
        if key[-1]=='combined':
            assert r['ticks']==trials[key[:-1]+('dense',)]['ticks']
            assert int(r['blocked'])==0 and int(r['budget'])==64*((int(r['cap'])+6)//8)
    limits=lookup(388,'seed profile mode')
    for r in limits.values():
        assert int(r['peak'])<=int(r['budget'])<=256
        assert r['guarded_ticks']==r['ticks'] and int(r['guarded_blocked'])==0
    mixed=lookup(389,'seed block profile stop rep policy')
    for key,r in mixed.items():
        assert int(r['flips'])==0 and int(r['ns'])>0
        assert int(r['peak'])<=int(r['budget'])
        if key[-1]!='fixed':
            assert r['ticks']==mixed[key[:-1]+('max',)]['ticks'] and int(r['blocked'])==0
        if key[-1] in ('guard','top'):
            assert r['budget']==limits[r['block'],r['profile'],'cap']['budget']
    for stage,field in ((390,'policy'),(391,'width')):
        for r in lookup(stage,'block profile '+field).values():
            assert int(r['flips'])==0
            assert 0<int(r['start'])<=int(r['initial'])<=int(r['mid_peak'])<=int(r['peak'])
            if r.get('policy')!='pack':
                assert r['ticks']==limits[r['block'],r['profile'],'cap']['ticks']
    for r in lookup(392,'seed block profile rep width').values():
        assert 0<int(r['pre_ns'])<=int(r['total_ns'])
        assert r['ticks']==limits[r['block'],r['profile'],'cap']['ticks']
        assert all(int(r[k])==0 for k in ('flips','prefix_words','y_words','trace_words'))
    for stage in (393,394,396):
        fields='block profile width rep policy'
        trials=lookup(stage,fields if stage==396 else 'seed '+fields)
        for key,r in trials.items():
            assert int(r['flips'])==0 and int(r['words'] or 0)==0
            assert 0<int(r['first_ns'])<=int(r['total_ns'])
            assert 0<=int(r['overlap_ns'])<=int(r['total_ns'])
            if key[-1] in ('bulk','serial'):
                assert int(r['overlap_ns'])==0
            if key[-1]!='bulk':
                assert r['ticks']==trials[key[:-1]+('dual',)]['ticks']
            if stage!=396:
                assert int(r['steps'])<=8*int(r['ticks'])
    for key,r in lookup(395,'block profile rep width order').items():
        assert int(r['flips'])==0 and int(r['total_ns'])>0
        if r['profile']=='long':
            assert int(r['ticks'])==248
    from statistics import median as paired_median
    actions=('bulk','q2','s2','q4','s4')
    for stage in (397,398):
        trials=lookup(stage,'block profile rep action')
        for key,r in trials.items():
            assert int(r['flips'])==0 and int(r['words'])==0
            assert 0<int(r['first_ns'])<=int(r['ns']) and int(r['cpu_ns'])>0
            selected=data[399][0][r['bucket']] if key[-1]=='adaptive' else key[-1]
            assert r['selected']==selected and selected in actions
            assert r['ticks']==trials[key[:-1]+(selected,)]['ticks']
    for r in data[399]:
        weight=float(r['weight'])
        def score(x):
            return int(x['ns'])+weight*int(x['cpu_ns'])
        for label in ('global','stop','light','wide','heavy'):
            cases=[x for x in data[397] if label=='global' or x['bucket']==label]
            denominators={(x['block'],x['profile'],x['rep']):score(x) for x in cases if x['action']=='bulk'}
            def relative(a):
                return paired_median(score(x)/denominators[x['block'],x['profile'],x['rep']]
                                     for x in cases if x['action']==a)
            assert r[label]==min(actions,key=relative)
    for r in data[400]:
        assert sum(int(r[k]) for k in ('light','stop','wide','heavy'))==512
        assert int(r['cycles'])>=512*64+int(r['stalls'])
        assert int(r['cells'])>0 and float(r['mhz'])>0
    observations=lookup(401,'path phase step policy')
    arms=('bulk','s2','s4')
    histories={}
    for r in data[401]:
        assert int(r['flips'])==0 and int(r['cpu_ns'])>0
        assert 0<int(r['feedback_us'])<=min(1048575,int(r['ns'])//1000)
        p=r['policy']
        if p in ('blind','aware'):
            key=(p,r['path'],r['cap'],r['cores'] if p=='aware' else None)
            visits,means=histories.get(key,(0,[0]*3))
            probe=visits%16<3
            idx=visits%16 if probe else means.index(min(means))
            assert r['arm']==arms[idx] and int(r['probe'])==int(probe)
            us=int(r['feedback_us'])
            means[idx]=us if visits<3 else (means[idx]+us)//2
            histories[key]=(visits+1,means)
        else:
            assert r['arm']==({'1':'bulk','2':'s2','4':'s4'}[r['cores']] if p=='capacity' else p)
    for r in lookup(402,'path context period shift').values():
        assert sum(int(r[a]) for a in arms)==96
        assert 0<int(r['probes'])<=96 and 0<=int(r['switches'])<96
        assert 0<=int(r['probe_excess_ns'])<=int(r['ns'])
    for r in lookup(403,'contexts seed').values():
        assert int(r['live'])==(192 if r['contexts']=='6' else 0)
        assert int(r['cycles'])>int(r['commits'])==2048+int(r['live'])
        assert int(r['cells'])>0 and float(r['mhz'])>0
    for r in lookup(404,'phase step policy').values():
        source=observations['1',r['phase'],r['step'],r['arm']]
        assert all(r[k]==source[k] for k in ('cores','cap','ns','cpu_ns'))
    shared=lookup(403,'contexts seed')
    for r in lookup(405,'seed').values():
        ref=shared['6',r['seed']]
        assert all(r[k]==ref[k] for k in ('contexts','cycles','commits','live'))
        assert float(r['mhz'])>0 and int(r['cells'])>0
    precision=lookup(406,'path bits range_bits')
    for key,r in precision.items():
        assert int(r['quantum_us'])==1<<(int(key[2])-int(key[1]))
        assert all(0<=int(r[k])<=96 for k in ('changes','saturations','zeros'))
        assert r['reference_ns']==precision[key[0],'20','20']['ns']
        if r['changes']=='0':
            assert r['ns']==r['reference_ns']
    routes=lookup(407,'bits seed')
    for key,r in routes.items():
        assert int(r['cells'])>0 and float(r['mhz'])>0
        assert int(r['grants'])==1392 and int(r['stalls'])+1392<int(r['cycles'])
        assert 0<int(r['reorders'])<1392
        assert all(r[k]==routes['20','1'][k] for k in ('cycles','grants','stalls','reorders'))
    transfer=lookup(408,'stage bits quantum_us')
    for key,r in transfer.items():
        assert int(r['jobs'])==len(data[int(key[0])])//(5 if key[0]=='397' else 6)
        assert r['reference_ns']==transfer[key[0],'20','1']['ns']
        assert 0<=int(r['changes'])<=int(r['jobs'])
        if r['changes']=='0':
            assert r['ns']==r['reference_ns']
    for key,r in lookup(409,'path order seed depth').items():
        assert 0<=int(r['max_skip'])<int(r['depth'])
        assert 0<=int(r['bypasses'])<=96
        assert int(r['cycles'])>=96+int(r['blocked'])
        if key[-1]=='1':
            assert int(r['bypasses'])==0
    streaming=lookup(410,'path order seed depth')
    for key,r in streaming.items():
        assert int(r['cycles'])>=96+int(r['blocked'])+1
        assert 0<=int(r['bypasses'])<96 and int(r['stalls'])>=0
        if key[-1]=='1':
            assert int(r['bypasses'])==0
    routed={i:lookup(i,'depth seed') for i in (411,412,414)}
    for stage,table in routed.items():
        for key,r in table.items():
            assert int(r['cells'])>0 and float(r['mhz'])>0
            if stage!=411:
                assert int(r['cycles'])==sum(1+int(t['cycles']) for t in data[410] if t['depth']==key[0])
            if stage==412:
                assert int(r['grants'])==6144
    for (stage,depth,order),r in lookup(413,'stage depth order').items():
        freq=[float(routed[int(stage)][depth,j]['mhz']) for j in ('1','2','3')]
        assert float(r['mhz'])==paired_median(freq) and float(r['minimum_mhz'])==min(freq)
        cycles=paired_median(int(t['cycles']) for t in data[410] if t['depth']==depth and t['order']==order)
        assert cycles==float(r['cycles']) and float(r['us_at_median'])==cycles/paired_median(freq)
        assert r['us_at_50']==(str(cycles/50) if min(freq)>=50 else '')
    rings=lookup(415,'path order seed depth')
    factors=lookup(416,'path order seed depth storage priority')
    for key,r in factors.items():
        assert int(r['cycles'])>=97 and int(r['peak'])<=6*int(r['depth'])
        assert 0<=int(r['stranded'])<=int(r['stalls'])
        if r['storage']=='shared':
            assert int(r['stranded'])==int(r['unused_slot_cycles'])==0
        if key[-2:]==('banks','rr'):
            assert all(r[k]==v for k,v in rings[key[:-2]].items())
    for r in lookup(418,'depth seed').values():
        assert int(r['grants'])==6144 and float(r['mhz'])>0
        assert int(r['cycles'])==sum(1+int(t['cycles']) for t in data[415] if t['depth']==r['depth'])
    lookup(417,'policy slots seed')
    for (policy,slots,order),r in lookup(419,'policy slots order').items():
        depth=int(slots)//6
        routes=[t for t in data[418] if int(t['depth'])==depth] if policy=='combined' else [
            t for t in data[417] if t['policy']==policy and t['slots']==slots]
        assert len(routes)==3
        freq=[float(t['mhz']) for t in routes]
        assert min(freq)==float(r['min_mhz']) and paired_median(freq)==float(r['mhz'])
        times=[int(t['cycles']) for t in data[416] if int(t['depth'])==depth and t['order']==order and
               (t['storage'],t['priority'])==(('shared','oldest') if policy=='shift' else ('banks','rr'))]
        assert len(times)==32 and paired_median(times)==float(r['cycles'])
        assert float(r['us'])==paired_median(times)/paired_median(freq)
    for r in lookup(420,'path order seed slots depth').values():
        assert int(r['extra'])+6*int(r['depth'])==int(r['slots'])
        assert int(r['cycles'])>=98 and 0<=int(r['skips'])<=96
    for r in lookup(421,'slots seed').values():
        assert int(r['cells'])>0 and float(r['mhz'])>0
        assert int(r['cycles'])==sum(1+int(t['cycles']) for t in data[420]
                                   if t['slots']==r['slots'] and t['depth']=='1')
    linked=lookup(422,'slots seed')
    for stage in (422,423,425):
        for (slots,seed),r in lookup(stage,'slots seed').items():
            assert int(r['cells'])>0 and float(r['mhz'])>0
            assert int(r['cycles'])==sum(1+int(t['cycles']) for t in data[416]
                if 6*int(t['depth'])==int(slots) and t['storage']=='shared' and t['priority']=='rr')
            if stage==425:
                assert int(r['grants'])==6144
            else:
                assert 0<int(r['full_exchange'])<=int(r['simultaneous'])<=6144
                assert all(r[k]==linked[slots,seed][k] for k in ('full_exchange','simultaneous'))
    stresses=lookup(424,'slots extra seed')
    for (slots,extra,seed),r in stresses.items():
        assert 0<int(r['singleton_replace'])<int(r['sent'])<int(r['cycles'])
        assert all(r[k]==stresses[slots,'0',seed][k] for k in ('sent','cycles','full_exchange','stalls'))
    for (stage,slots,order),r in lookup(426,'stage slots order').items():
        source=[t for t in data[int(stage)] if t.get('policy','banks')=='banks'
                and int(t.get('slots',0) or 0)==int(slots)] if stage!='418' else [
                    t for t in data[418] if int(t['depth'])*6==int(slots)]
        assert len(source)==3 and float(r['mhz'])==paired_median(float(t['mhz']) for t in source)
        assert float(r['us'])==float(r['cycles'])/float(r['mhz'])
    for key,r in lookup(427,'stage slots ns_per_unit order route_seed').items():
        assert float(r['us'])==float(r['cycles'])/float(r['mhz'])
        assert 0<float(r['cycles']) and int(r['ns_per_unit']) in (20,40,80)
    for stage in (428,429,431):
        for key,r in lookup(stage,'slots seed').items():
            assert int(r['cells'])>0 and float(r['mhz'])>0
            assert all(r[k]==linked[key][k] for k in ('cycles','full_exchange','simultaneous'))
    churn=lookup(430,'slots mode seed')
    for (slots,mode,seed),r in churn.items():
        base=stresses[slots,'0',seed]
        assert r['full_exchange']==base['full_exchange']
        assert r['singleton_replace']==base['singleton_replace']
        assert int(r['cycles'])==int(base['cycles'])+5*sum((3,17,129,1024,1900))
        assert int(r['resets'])==30 and int(r['admissions'])>=int(base['sent'])
        assert r['admissions']==churn[slots,'eager',seed]['admissions']
    activity=lookup(432,'slots mode')
    for (slots,mode),r in activity.items():
        base=linked[slots,'1']
        assert int(r['active_cycles'])==int(base['cycles'])-64
        assert min(int(r[k]) for k in ('allocator_flips','link_flips','unknown_pairs'))>=0
        if mode in ('base','bypass'):
            exchanges='full_exchange' if mode=='base' else 'simultaneous'
            assert int(r['allocator_flips'])==2*(6144-int(base[exchanges]))
    for stage in (433,434):
        trials=lookup(stage,'seed block profile width budget rep mode')
        for key,r in trials.items():
            assert int(r['flips'])==int(r['words'] or 0)==0 and int(r['ns'])>0
            hist=[int(r[f'n{i}']) for i in range(1,9)]
            assert sum(hist)==int(r['ticks'])
            useful=sum(i*n for i,n in enumerate(hist,1))
            rounded=sum((1<<(i-1).bit_length())*n for i,n in enumerate(hist,1))
            assert useful==int(r['useful']) and useful+int(r['blocked'])<=8*sum(hist)
            assert int(r['issued'])==dict(pad=8*sum(hist),round=rounded,exact=useful,tile=useful)[r['mode']]
            ref=trials[key[:-1]+('pad',)]
            assert all(r[k]==ref[k] for k in ('n1','n2','n3','n4','n5','n6','n7','n8','blocked'))
    for stage in (435,437):
        trials=lookup(stage,'block profile width workers rep mode')
        for key,r in trials.items():
            assert int(r['flips'])==int(r['words'])==0 and int(r['total_ns'])>0
            assert r['ticks']==trials[key[:-1]+('original',)]['ticks']
            if stage==437 and r['mode']=='switch':
                assert r['selected']==('original' if r['profile'] in ('short','long') else 'exact')
    for stage in (436,438):
        for key,r in lookup(stage,'method seed').items():
            assert float(r['mhz'])>0 and int(r['cells'])>0
            assert int(r.get('masks',r.get('vectors')))==(256 if stage==436 else 1024)
    exact_modes=('base','vec','x0','w0','both')
    frozen=lookup(439,'seed block mode')
    for key,r in frozen.items():
        assert int(r['positions'])==512 and 0<int(r['kept_macs'])<=16*int(r['vectors'])<=512*1536
        if r['mode'] in exact_modes:
            assert int(r['changed_values'])==int(r['max_error'])==int(r['flips'])==0
        if r['mode']=='both':
            assert int(r['kept_macs'])<=min(int(frozen[key[:-1]+(m,)]['kept_macs']) for m in ('x0','w0'))
    for stage,fields in ((440,'seed window rep mode'),(441,'seed block score rep mode')):
        trials=lookup(stage,fields)
        for key,r in trials.items():
            assert int(r['ns'])>0
            if r['mode'] in exact_modes:
                assert int(r['flips'] or 0)==int(r.get('changed_values',0))==0
            if stage==440:
                assert 0<=int(r['flips'])<=32-int(r['first'])
                assert (int(r['first'])==32)==(int(r['flips'])==0)
            elif r['score']=='0':
                assert r['flips']==''
    certs=lookup(442,'seed block mode bound')
    for key,r in certs.items():
        assert int(r['false_accept'])==0 and int(r['certified'])+int(r['flips'])<=int(r['positions'])
        assert int(r['certified'])<=int(certs[key[:3]+('winner',)]['certified'])
    for stage,fields in ((443,'seed block rep mode'),(444,'seed window rep mode')):
        for key,r in lookup(stage,fields).items():
            assert int(r['flips'])==0 and int(r['ns'])>0
            assert 0<=int(r['certified'])<=int(r.get('positions',32))
            if stage==443 and r['mode']!='base':
                assert r['certified']==certs[key[:2]+tuple(r['mode'].split('_'))]['certified']
    with (root/'stage447/orders.csv').open() as f:
        orders=list(csv.DictReader(f))
    assert len(orders)==216
    assert {(r['seed'],r['order'],int(r['group'])) for r in orders}=={
        (str(seed),order,g) for seed in range(116,119)
        for order in ('identity','weight','joint') for g in range(24)}
    for r in orders:
        assert sorted(r[k] for k in 'abcd')==list('0123')
    schedules=lookup(447,'seed block order mode')
    original=lookup(445,'seed block mode')
    for stage,order in [(445,'identity'),(448,'joint')]:
        for key,r in lookup(stage,'seed block mode').items():
            assert int(r['beats'])==24576 and 0<=int(r['taken'])<=98304
            assert r['taken']==original[key]['taken']
            if key[-1]=='dense':
                assert int(r['taken'])==98304
            if key[-1] in ('dense','both'):
                model=schedules[key[:2]+(order,key[-1])]
                assert all(r[k]==model[k] for k in r if k.endswith('_bits'))
    for key,r in schedules.items():
        assert r['acc_bits']==schedules[key[:3]+('dense',)]['acc_bits']
    for stage,field in [(446,'mode'),(449,'variant')]:
        for key,r in lookup(stage,field+' seed').items():
            assert int(r['cells'])>0 and float(r['mhz'])>0 and int(r['ram'])==0
            assert int(r.get('beats',24576))==24576
    links=lookup(450,'seed block mode scheme')
    for key,r in links.items():
        wires={'plain':32,'word':33,'lane':37}[key[-1]]
        assert int(r['wires'])==wires and int(r['beats'])==24576
        assert 0<=int(r['flags'])<=(wires-32)*24576
        plain=int(links[key[:3]+('plain',)]['data'])
        assert 0<=int(r['data']) and int(r['data'])+int(r['flags'])<=plain
        if key[2]=='binary':
            ref=original[key[:2]+('dense',)]
            assert 4*plain==int(ref['x_bits'])+4*int(ref['w_bits'])
    for stage,modes in [(450,('binary','gray','magnitude','xor2','xor3','full')),
                        (452,('star2','star3','star4'))]:
        with (root/f'stage{stage}/maps.csv').open() as f:
            maps=list(csv.DictReader(f))
        assert len(maps)==len(modes)*15
        assert {(int(r['seed']),r['mode'],int(r['lane'])) for r in maps}=={
            (s,m,i) for s in range(116,119) for m in modes for i in range(5)}
        for r in maps:
            c=bytes.fromhex(r['codes'])
            assert sorted(c)==list(range(256 if r['lane']=='0' else 64))
            if stage==452:
                assert all(c[y]==x for x,y in enumerate(c))
    for key,r in lookup(452,'seed block mode').items():
        assert int(r['beats'])==24576 and 0<int(r['changes'])<=32*24576
    for stage in (451,453):
        for r in lookup(stage,'mode seed').values():
            assert int(r['cells'])>0 and float(r['mhz'])>0 and int(r['beats'])==24576
    reuse=lookup(454,'seed block variant')
    for (seed,block,name),r in reuse.items():
        assert int(r['activation'])+int(r['weights'])==int(r['total'])
        assert int(r['beats'])==24576
        if name.startswith('identity'):
            assert r['total']==links[seed,block,name.split('_')[1],'plain']['data']
    for (variant,seed),r in lookup(455,'variant seed').items():
        assert r['changes']==reuse['116','0',variant.rsplit('_',1)[0]]['total']
        assert int(r['beats'])==24576 and int(r['cells'])>0 and float(r['mhz'])>0
    phases={}
    previous={}
    for key,r in lookup(456,'seed start mode step').items():
        sched=r['schedule']
        assert len(sched)==96 and all(sorted(sched[i:i+4])==list('0123') for i in range(0,96,4))
        assert int(r['next_cost'])<=int(r['train'])
        if key[-1]=='0':
            phases[key[:3]+('initial',)]=r
            seed,start,mode=key[:3]
            name='_'.join([start,mode,'identity' if mode=='binary' else start])
            for b in ('0','2'):
                assert r['block'+b]==reuse[seed,b,name]['total']
        else:
            assert int(r['train'])<=int(previous[key[:3]]['next_cost'])
        if r['train']==r['next_cost']:
            phases[key[:3]+('final',)]=r
        previous[key[:3]]=r
    assert len(phases)==36
    for key,r in lookup(457,'seed block start mode phase gating').items():
        seed,b,start,mode,phase,gating=key
        assert r['link_bits']==phases[seed,start,mode,phase]['block'+b]
        assert int(r['total'])==sum(int(r[k]) for k in ('input_bits','link_bits','mac_bits'))
        if phase=='initial':
            mac=schedules[seed,b,start,gating]
            assert int(r['mac_bits'])==sum(int(v) for k,v in mac.items() if k.endswith('_bits'))
    combined=lookup(458,'seed block start mode gating')
    for key,r in combined.items():
        assert len(r['schedule'])==96
        assert all(sorted(r['schedule'][i:i+4])==list('0123') for i in range(0,96,4))
        assert int(r['total'])==sum(int(r[k]) for k in ('input_bits','link_bits','mac_bits'))
        ref=combined[key[:1]+('0',)+key[2:]]
        assert all(r[k]==ref[k] for k in ('train','schedule','steps'))
    for key,r in lookup(459,'seed block start').items():
        ref=combined[key+('full','both')]
        assert int(r['beats'])==24576
        assert all(r[k]==ref[k] for k in ('input_bits','link_bits','mac_bits','total'))
    with (root/'stage460/starts.csv').open() as f:
        starts=list(csv.DictReader(f))
    assert len(starts)==33
    long_runs=lookup(460,'seed block policy')
    for seed in ('116','117','118'):
        pool=[r for r in starts if r['seed']==seed]
        assert [r['start'] for r in pool]==['prior','identity','joint']+[f'random{i}' for i in range(8)]
        for r in pool[1:3]:
            ref=combined[seed,'0',r['start'],'full','both']
            assert r['train']==ref['train'] and r['schedule']==ref['schedule']
        for block in ('1','3','4','5'):
            for policy in ('prior','identity','joint','best2','best10'):
                r=long_runs[seed,block,policy]
                assert int(r['positions'])==512
                assert int(r['total'])==sum(int(r[k]) for k in ('input_bits','link_bits','mac_bits'))
                if policy.startswith('best'):
                    n=int(policy[4:])
                    assert r['start']==min(pool[1:n+1],key=lambda x:int(x['train']))['start']
                else:
                    assert r['start']==policy
    loads=lookup(461,'seed placement signal bit')
    for (seed,p,name,bit),r in loads.items():
        assert int(r['sinks'])>0 and int(r['wires'])>0
        assert r['sinks']==loads[seed,'1',name,bit]['sinks']
    physical=lookup(462,'seed block policy placement')
    for (seed,b,policy,p),r in physical.items():
        ref=physical[seed,b,policy,'1']
        assert int(r['wires'])>0 and int(r['sinks'])>=int(r['changes'])>0
        assert r['changes']==ref['changes'] and r['sinks']==ref['sinks']
        if policy=='prior':
            assert r['changes']==long_runs[seed,b,'best10']['total']
    with (root/'stage462/orders.csv').open() as f:
        orders462={(r['seed'],r['policy']):r['schedule'] for r in csv.DictReader(f)}
    assert len(orders462)==9
    transfer=lookup(463,'seed block target fit')
    for (seed,b,p,fit),r in transfer.items():
        assert fit in ('1','2','3',''.join(i for i in '123' if i!=p))
        assert int(r['wires'])>0
        assert len(r['schedule'])==96 and all(sorted(r['schedule'][i:i+4])==list('0123') for i in range(0,96,4))
        assert r['schedule']==transfer[seed,'1',p,fit]['schedule']
        if fit=='1':
            assert r['schedule']==orders462[seed,'wires']
            assert r['wires']==physical[seed,b,'wires',p]['wires']
    for stage,placements,modes in [(464,range(1,4),('base','alternate','spatial','all')),
                                   (466,range(4,7),('base','spatial')),
                                   (468,range(7,10),('base','spatial'))]:
        routes=lookup(stage,'head mode placement')
        assert set(routes)=={(str(h),mode,str(p)) for h in range(116,119)
                             for mode in modes for p in placements}
        for (head,mode,p),r in routes.items():
            base=routes[head,'base',p]
            assert int(r['regs'])-int(base['regs'])=={'base':0,'alternate':8,'spatial':8,'all':24}[mode]
            assert int(r['cells'])>=int(r['regs'])>0 and float(r['mhz'])>0 and int(r['wires'])>0
    gates=lookup(465,'head mode')
    for (head,mode),r in gates.items():
        assert (head,mode,'1') in lookup(464,'head mode placement')
        assert int(r['beats'])==int(r['lane_sums'])==3072
        assert 0<int(r['bus_changes'])==int(gates[head,'base']['bus_changes'])
    pilot=lookup(464,'head mode placement')
    routes=lookup(466,'head mode placement')
    for (head,p,policy),r in lookup(467,'head placement policy').items():
        wins=sum(float(pilot[head,'spatial',q]['mhz'])>float(pilot[head,'base',q]['mhz']) for q in '123')
        chosen='spatial' if wins>={'always':0,'median':2,'strict':3}[policy] else 'base'
        assert r['mode']==chosen
        for metric in ('mhz','cells','wires'):
            assert float(r['delta_'+metric])==float(routes[head,chosen,p][metric])-float(routes[head,'base',p][metric])
    for stage in (469,470,472):
        timing=lookup(stage,'head mode placement')
        for (head,mode,p),r in timing.items():
            assert 0<float(r['route_ns'])<=float(r['delay_ns'])
            assert abs(1000/float(r['mhz'])-float(r['delay_ns']))<1e-4
            assert int(r['cells'])>=int(r['regs'])>0 and int(r['wires'])>0
            if stage==469:
                ref=pilot[head,'base',p]
                if mode=='base':
                    assert all(ref[k]==r[k] for k in ('cells','regs','mhz','wires'))
                assert int(r['regs'])-int(ref['regs'])=={'base':0,'single':1,'mirror':4}[mode]
                assert mode!='mirror' or r['operand']!='bus'
            if stage==472:
                assert int(r['latency'])=={'split3':5,'decoded':6}[mode]
    for (head,mode,trace),r in lookup(471,'head mode trace').items():
        assert int(r['beats'])==int(r['lane_sums'])=={'native':12288,'pairs':16384}[trace]
        assert int(r['cycles'])>=int(r['beats'])+5
    for stage,modes,placements in ((473,('dense','bus','ahead'),'456'),
                                   (475,('decoded','ahead','late'),'789')):
        routes=lookup(stage,'head mode placement')
        assert set(routes)=={(str(h),m,p) for h in range(116,119) for m in modes for p in placements}
        for (h,m,p),r in routes.items():
            assert 0<float(r['route_ns'])<=float(r['delay_ns'])
            assert abs(1000/float(r['mhz'])-float(r['delay_ns']))<1e-4
            assert int(r['cells'])>=int(r['regs'])>0 and int(r['wires'])>0
            assert int(r['latency'])==(6 if m=='decoded' else 5)
    for r in lookup(474,'head').values():
        assert int(r['cycles'])==24000
        assert 0<int(r['resets'])<int(r['bubbles'])<24000
        assert 0<int(r['results'])<=6000 and 0<int(r['active'])<=96000
    activity=lookup(476,'head mode')
    for (h,m),r in activity.items():
        assert int(r['beats'])==12288
        assert r['input_link']==activity[h,'split3']['input_link']
        assert int(r['total'])==sum(int(r[k]) for k in ('input_link','mac','extra'))
        if m in ('bus','ahead','decoded'):
            assert r['mac']==activity[h,'split3']['mac']
        if m in ('split3','dense','bus'):
            assert int(r['extra'])==0
        if m in ('ahead','late'):
            assert 0<int(r['extra'])==int(activity[h,'ahead']['extra'])
    folded={}
    for stage,modes in ((477,('p4','p2','p1')),(478,('mux2','local2','mux1','local1'))):
        runs=lookup(stage,'head mode placement')
        assert set(runs)=={(str(h),m,p) for h in range(116,119) for m in modes for p in '456'}
        for (head,mode,p),r in runs.items():
            slots=4//int(mode[-1])
            assert int(r['slots'])==slots and int(r['latency'])==4+slots
            assert int(r['cycles'])==3072*slots+5 and int(r['gap_cycles'])==3072*slots+881
            assert abs(1000/float(r['mhz'])-float(r['delay_ns']))<1e-4
            assert int(r['cells'])>=int(r['regs'])>0
            folded[head,mode]=r
    toggles=lookup(479,'head mode')
    assert set(toggles)==set(folded)
    for key,r in toggles.items():
        assert r['cycles']==folded[key]['cycles'] and int(r['flips'])>0
        if not key[1].startswith('p'):
            assert r['flips']==toggles[key[0],'p4']['flips']
    supply=lookup(480,'mode burst depth')
    for (mode,burst,depth),r in supply.items():
        assert 0<=int(r['peak'])<=int(depth) and int(r['stalls'])>=0
        assert int(r['cycles'])>=int(folded['116',mode]['cycles'])
        if burst=='1' or int(depth)>=6:
            assert int(r['stalls'])==0
    for key,r in lookup(481,'kind mode burst depth').items():
        assert key[0] in ('shift','ring')
        assert all(r[k]==supply[key[1:]][k] for k in ('peak','stalls','cycles'))
    for stage,kinds in [(482,('shift','ring')),(483,('stored','implicit'))]:
        routed=lookup(stage,'head mode placement')
        assert set(routed)=={(str(h),kind+p,seed) for h in range(116,119)
                             for kind in kinds for p in '12' for seed in '456'}
        for (h,mode,placement),r in routed.items():
            d={'1':'6','2':'4'}[mode[-1]]
            assert r['depth']==d and r['cycles']==supply['p'+mode[-1],'8',d]['cycles']
            assert int(r['ram'])=={'shift':0,'ring':3 if d=='6' else 0,'stored':3,'implicit':2}[mode[:-1]]
            assert int(r['cells'])>=int(r['regs'])>0 and float(r['mhz'])>0
    gates484=lookup(484,'mode')
    for (mode,),r in gates484.items():
        assert int(r['beats'])==768 and int(r['burst'])==16
        assert r['depth']==r['peak'] and int(r['stalls'])>0
        assert r['cycles']==gates484['stored'+mode[-1],]['cycles']
    for (mode,p,d),r in lookup(485,'mode placement depth').items():
        assert int(r['ram'])==2 and d==r['peak']
        assert (int(r['stalls'])==0)==(int(d)>6)
        if int(d)<=6:
            assert all(r[k]==routed['116',mode,p][k] for k in ('cells','regs','mhz','wires'))
    auto=lookup(482,'head mode placement')
    for (mode,),r in lookup(486,'mode').items():
        assert r['ram']==auto['116',mode,'4']['ram']
        assert all(r[k]==gates484['stored'+mode[-1],][k] for k in ('depth','beats','burst','peak','stalls','cycles'))
    policies=lookup(487,'pattern seed reserve mode flow')
    for (pat,seed,res,mode,flow),r in policies.items():
        assert int(r['peak'])<=8-int(res)
        assert int(r['jobs'])+int(policies[pat,seed,res,mode,str(1-int(flow))]['jobs'])==384
        assert r['cycles']==policies[pat,seed,'4','rr','0']['cycles']
        assert 0<=int(r['p95'])<=int(r['worst'])
        assert int(r['max_skip'])<={'rr':1,'cap3':3,'long':384,'old':7}[mode]
    for (res,mode),r in lookup(488,'reserve mode').items():
        assert int(r['issues'])==int(r['grants'])==6144
        assert int(r['cycles'])==sum(int(v['cycles'])-19 for k,v in policies.items()
                                       if k[2:]==(res,mode,'0'))
    for (head,pat,res,mode),r in lookup(490,'head pattern reserve mode').items():
        assert int(r['jobs'])==384 and r['cycles']==policies[pat,'11',res,mode,'0']['cycles']
    standalone=lookup(489,'reserve mode placement')
    integrated=lookup(491,'reserve mode placement')
    assert standalone.keys()==integrated.keys()
    for k,r in integrated.items():
        assert int(r['cells'])>int(standalone[k]['cells'])>0
        assert float(standalone[k]['mhz'])>0 and 0<float(r['route_ns'])<=float(r['delay_ns'])
        assert abs(1000/float(r['mhz'])-float(r['delay_ns']))<1e-4
    for n in (492,495):
        for (m,p),r in lookup(n,'mode placement').items():
            assert int(r['cells'])>=int(r['regs'])>0 and int(r['wires'])>0
            assert 0<float(r['route_ns'])<=float(r['delay_ns'])
            assert abs(1000/float(r['mhz'])-float(r['delay_ns']))<1e-4
    comparisons=lookup(493,'pattern seed mode flow')
    for (pat,seed,m,flow),r in comparisons.items():
        ref=policies[pat,seed,'1','rr',flow]
        assert r['cycles']==ref['cycles'] and r['jobs']==ref['jobs']
        assert r['changed']==comparisons[pat,seed,m,'0']['changed']
        if m!='lock':
            assert int(r['changed'])==0
            assert all(r[k]==ref[k] for k in ref if k!='mode')
    for (h,pat,m),r in lookup(494,'head pattern mode').items():
        assert int(r['jobs'])==384
        assert r['cycles']==comparisons[pat,'11','revise' if m=='timer' else m,'0']['cycles']
    for r in lookup(496,'head').values():
        assert int(r['cycles'])==12000 and int(r['resets'])>0
        assert 0<int(r['exchanges'])<=int(r['issued'])
        assert 0<int(r['done'])<=int(r['issued'])
    window=lookup(497,'profile seed depth')
    for (profile,seed,d),r in window.items():
        assert 0<int(r['peak'])<=int(d) and int(r['cycles'])>=1033
        assert 0<=int(r['overtakes'])<=256 and int(r['blocked'])>=0
    for (h,profile,seed,d),r in lookup(498,'head profile seed depth').items():
        assert int(r['jobs'])==64 and r['cycles']==window[profile,seed,d]['cycles']
    ports=lookup(500,'profile seed depth period policy')
    for key,r in ports.items():
        if key[-1]=='ordered':
            assert int(r['overtakes'])==0
        if key[-2:]==('1','due'):
            assert all(r[k]==window[key[:3]][k] for k in ('cycles','peak','overtakes','blocked','refused'))
    with (root/'stage501/checks.csv').open() as f:
        checked=list(csv.DictReader(f))
    assert len(checked)==36
    for r in checked:
        assert r['cycles']==ports[r['profile'],'41',r['depth'],r['period'],r['policy']]['cycles']
    implementations={'full':lookup(499,'depth placement'),'compact':lookup(501,'depth placement')}
    for routed in implementations.values():
        for r in routed.values():
            assert int(r['cells'])>=int(r['regs'])>0 and float(r['mhz'])>0 and int(r['ram'])>=0
    for (d,m),r in lookup(502,'depth mode').items():
        ref=ports['tail','41',d,'4','due']
        assert r['cycles']==ref['cycles'] and r['overtakes']==ref['overtakes']
        assert all(r['ram']==implementations[m][d,p]['ram'] for p in '456')
    jobs503=lookup(503,'profile seed depth policy')
    for key,r in jobs503.items():
        assert 0<=int(r['blocked'])<int(r['cycles'])
        assert 0<=int(r['peak'])<=int(r['changed'])<=64
        if key[-1] in ('stream','complete'):
            assert int(r['bypass'])==int(r['changed'])==0
    for (h,p,s,d,m),r in lookup(504,'head profile seed depth policy').items():
        assert int(r['jobs'])==64 and r['cycles']==jobs503[p,s,d,m]['cycles']
    for stage in (505,507):
        for (d,m,p),r in lookup(stage,'depth policy placement').items():
            assert int(r['cells'])>=int(r['regs'])>0 and float(r['mhz'])>0
            assert int(r['ram'])>=0 and int(r['wires'])>0
    for (p,s,limit),r in lookup(506,'profile seed limit').items():
        assert 0<=int(r['peak'])<int(limit)
        assert 0<=int(r['bypass'])<=64 and 0<=int(r['changed'])<=64
        if limit=='8':
            ref=jobs503[p,s,'16','skip']
            assert all(r[k]==ref[k] for k in ('cycles','peak','changed','bypass'))
    ordered506=lookup(506,'profile seed limit')
    routes507=lookup(507,'depth policy placement')
    for (limit,),r in lookup(508,'limit').items():
        ref=ordered506['tail',r['seed'],limit]
        assert all(r[k]==ref[k] for k in ('cycles','peak'))
        assert all(r['ram']==routes507['16',limit,p]['ram'] for p in '456')
    local=lookup(509,'profile seed depth policy')
    with (root/'stage512/model.csv').open() as f:
        interleaved=list(csv.DictReader(f))
    assert len(interleaved)==64
    for r in interleaved:
        key=tuple(r[k] for k in ('profile','seed','depth','policy'))
        assert key not in local
        local[key]=r
    for r in local.values():
        assert 0<=int(r['changed'])<=64
        assert 0<=int(r['blocked'])<int(r['cycles']) and 0<=int(r['full_stalls'])<int(r['cycles'])
    for n in (510,512):
        for (h,p,s,d,m),r in lookup(n,'head profile seed depth policy').items():
            assert int(r['jobs'])==64 and r['cycles']==local[p,s,d,m]['cycles']
    prices={}
    for n in (511,513):
        for k,r in lookup(n,'depth policy placement').items():
            assert int(r['cells'])>=int(r['regs'])>0 and float(r['mhz'])>0
            assert k not in prices
            prices[k]=r
    for (d,m),r in lookup(514,'depth policy').items():
        ref=local['tail',r['seed'],d,m]
        assert all(r[k]==ref[k] for k in ('cycles','changed'))
        assert all(r['ram']==prices[d,m,p]['ram'] for p in '456')
    for k,r in lookup(515,'skew seed policy').items():
        assert int(r['cycles'])==max(int(r['last0']),int(r['last1']))
        assert min(int(r['gap0']),int(r['gap1']))>=16
    writers=lookup(516,'profile seed depth policy')
    for (p,s,d,m),r in writers.items():
        assert 0<=int(r['changed'])<=64
        assert all(0<=int(r[k])<int(r['cycles']) for k in ('blocked','full_stalls'))
        if p in ('fast','fixed'):
            assert r['cycles']==writers[p,s,d,'strict']['cycles']
    for (h,p,s,d,m),r in lookup(517,'head profile seed depth policy').items():
        assert r['jobs']=='64' and r['cycles']==writers[p,s,d,m]['cycles']
    dual_prices=lookup(518,'depth policy placement')
    for r in dual_prices.values():
        assert int(r['cells'])>=int(r['regs'])>0 and float(r['mhz'])>0
    for k,r in lookup(519,'skew seed policy').items():
        assert int(r['cycles'])==max(int(r['last0']),int(r['last1']))
        assert min(int(r['gap0']),int(r['gap1']))>=16
    for (d,m),r in lookup(520,'depth policy').items():
        ref=writers['tail',r['seed'],d,m]
        assert all(r[k]==ref[k] for k in ('cycles','changed'))
        assert all(r['ram']==dual_prices[d,m,p]['ram'] for p in '456')
    lead=lookup(521,'depth skew seed policy')
    old_skew=lookup(519,'skew seed policy')
    for (d,k,s,m),r in lead.items():
        if m.isdigit():
            assert 1<=int(r['peak'])<=int(m)
        if d=='16' and int(s)<59 and m in ('strict','bypass'):
            assert all(r[x]==old_skew[k,s,m][x] for x in ('cycles','gap0','gap1'))
    for (k,s,m),r in lookup(522,'skew seed policy').items():
        assert 83<=int(s)<=98 and m in ('strict','bypass','3','6')
        assert int(r['cycles'])==max(int(r['last0']),int(r['last1']))
        assert min(int(r['gap0']),int(r['gap1']))>=16
    cap_price=lookup(523,'depth policy placement')
    for r in cap_price.values():
        assert int(r['cells'])>=int(r['regs'])>0 and float(r['mhz'])>0
    for (d,m),r in lookup(524,'depth policy').items():
        assert int(r['cycles'])>=1024 and 0<=int(r['changed'])<=64
        assert all(r['ram']==cap_price[d,m,p]['ram'] for p in '456')
    for n in (525,528,530):
        paths=lookup(n,'depth policy placement')
        for (d,m,p),r in paths.items():
            assert d=='16' and int(r['cells'])>=int(r['regs'])>0
            assert 0<float(r['route_ns'])<float(r['delay_ns'])
            assert abs(float(r['delay_ns'])-1000/float(r['mhz']))<1e-4
            if n==525 and m=='base':
                assert all(r[k]==cap_price[d,'3',p][k] for k in ('cells','regs','mhz','wires'))
    held=lookup(522,'skew seed policy')
    retimed=lookup(526,'skew seed policy')
    for (k,s,m),r in retimed.items():
        assert int(r['cycles'])==max(int(r['last0']),int(r['last1']))
        ref=held[k,s,'3'] if m=='parallel' else retimed[k,s,'defer']
        assert all(r[x]==ref[x] for x in ('cycles','last0','last1','gap0','gap1'))
    mapped=lookup(527,'depth policy')
    older=lookup(524,'depth policy')
    for (d,m),r in mapped.items():
        ref=older[d,'3'] if m=='parallel' else mapped[d,'defer']
        assert all(r[x]==ref[x] for x in ('seed','cycles','changed','ram'))
    for (k,s,m),r in lookup(529,'skew seed policy').items():
        assert (k,s,m) in held and int(r['cycles'])==max(int(r['last0']),int(r['last1']))
        assert min(int(r['gap0']),int(r['gap1']))>=16
    clocks={}
    for n in (528,530):
        for (d,m,p),r in lookup(n,'depth policy placement').items():
            clocks[('wait_'+m if n==530 else m),p]=r['mhz']
    times=lookup(531,'policy placement tail_ns skew seed')
    grid=lookup(532,'policy placement tail_ns skew seed mhz')
    spread=lookup(534,'policy placement tail_ns skew seed mhz')
    assert grid.keys()==spread.keys()
    for (m,p,t,k,s),r in times.items():
        assert clocks[m,p]==r['mhz']
    for r in (*times.values(),*grid.values(),*spread.values()):
        assert abs(float(r['us'])*float(r['mhz'])-int(r['cycles']))<1e-8
        assert 16<=min(int(r['gap0']),int(r['gap1']))
    controls=lookup(529,'skew seed policy')
    for (m,p,t,k,s,h),r in grid.items():
        assert p=='0' and 98<=int(h)<=102
        if t=='640' and h=='100':
            ref=retimed[k,s,m] if m=='both' else controls[k,s,m[5:]]
            assert all(r[x]==ref[x] for x in ('cycles','gap0','gap1'))
    for key,r in lookup(533,'policy placement tail_ns skew seed').items():
        assert r['jobs']=='64' and all(r[x]==times[key][x] for x in ('mhz','cycles'))
    watch=lookup(536,'depth policy placement')
    for (d,m,p),r in watch.items():
        assert d=='16' and int(r['regs'])==426+(int(m).bit_length()-1)
        assert abs(float(r['delay_ns'])-1000/float(r['mhz']))<1e-4
        clocks[m,p]=r['mhz']
    for n in (535,537,540):
        group=lookup(n,'policy placement tail_ns skew seed')
        for (m,p,t,k,s),r in group.items():
            h=r['mhz']
            assert h==('100' if p=='0' else clocks[m,p])
            assert abs(float(r['us'])*float(h)-int(r['cycles']))<1e-8
            if n==535 and not m.isdigit():
                assert r['cycles']==grid[m,p,t,k,s,h]['cycles']
            if n!=535:
                assert 99<=int(s)<=114 and r['spread']=='4'
            release=int(r['released'])
            if release:
                assert int(m)<=release<=int(r['cycles'])
            elif m.isdigit():
                assert int(r['peak'])<=3
                if p=='0':
                    assert r['cycles']==group['both',p,t,k,s]['cycles']
        if n==537:
            timed=group
        if n==540:
            common=group
    for key,r in lookup(538,'policy placement tail_ns skew seed').items():
        assert r['jobs']=='64' and all(r[x]==timed[key][x] for x in ('mhz','cycles','released'))
    for (d,m),r in lookup(539,'depth policy').items():
        ref=common[m,'0','1280','even',r['seed']]
        assert d=='16' and r['ram']=='2' and all(r[x]==ref[x] for x in ('cycles','released'))
    guard=lookup(542,'depth policy placement')
    for (d,m,p),r in guard.items():
        cap=m.lstrip('abcdefghijklmnopqrstuvwxyz')
        assert int(r['regs'])==int(watch[d,cap,p]['regs'])+int(m.startswith('response'))
        assert abs(float(r['delay_ns'])-1000/float(r['mhz']))<1e-4
    for n in (541,543):
        arms=lookup(n,'policy placement tail_ns skew seed stress')
        for (m,p,t,k,s,z),r in arms.items():
            cap=m.lstrip('abcdefghijklmnopqrstuvwxyz')
            trigger=m[:-len(cap)]
            assert 0<int(r['reply'])<int(r['pop'])<int(r['cycles'])
            start={'reset':0,'response':int(r['reply']),'pop':int(r['pop'])}[trigger]
            assert not int(r['released']) or start+int(cap)<=int(r['released'])<=int(r['cycles'])
            assert abs(float(r['us'])*float(r['mhz'])-int(r['cycles']))<1e-8
            if n==541:
                assert r['mhz']=='100' and p=='0'
                if z=='0' and trigger=='reset':
                    assert all(r[x]==common[cap,p,t,k,s][x] for x in ('cycles','released'))
            else:
                price=watch['16',cap,p] if trigger=='reset' else guard['16',m,p]
                assert r['mhz']==price['mhz'] and 115<=int(s)<=122
        if n==541:
            arm_ref=arms
    for (m,z,t,k,s),r in lookup(544,'policy stress tail_ns skew seed').items():
        ref=arm_ref[m,'0',t,k,s,z]
        assert r['jobs']=='64' and r['armed']==ref['reply' if m.startswith('response') else 'pop']
        assert all(r[x]==ref[x] for x in ('cycles','released'))
    for (d,m),r in lookup(545,'depth policy').items():
        ref=arm_ref[m,'0','1280','even',r['seed'],'1']
        assert r['ram']=='2' and all(r[x]==ref[x] for x in ('cycles','released'))
    reversible=lookup(547,'depth policy placement')
    for (d,m,p),r in reversible.items():
        assert int(r['cells'])>=int(r['regs'])>0
        assert abs(float(r['delay_ns'])-1000/float(r['mhz']))<1e-4
    for n in (546,548):
        restore=lookup(n,'policy placement tail_ns skew seed')
        for (m,p,t,k,s),r in restore.items():
            assert int(r['opened'])-int(r['closed']) in (0,1)
            assert 0<=int(r['exceptions'])<=int(r['stalled'])<=int(r['closed'])
            assert 0<int(r['peak'])<=(7 if m.startswith('tight') else 128)
            assert abs(float(r['us'])*float(r['mhz'])-int(r['cycles']))<1e-8
            if m=='once':
                assert r['closed']=='0'
            if n==546:
                assert p=='0' and r['mhz']=='100'
                if m=='once':
                    ref=common['16',p,t,k,s]
                    assert r['cycles']==ref['cycles'] and r['peak']==ref['peak']
                    assert int(r['opened'])==int(int(ref['released'])>0)
            else:
                price=watch['16','16',p] if m=='once' else reversible['16',m,p]
                assert r['mhz']==price['mhz'] and 123<=int(s)<=138
        if n==546:
            restore_ref=restore
    restore_rtl=lookup(549,'policy tail_ns skew seed')
    for (m,t,k,s),r in restore_rtl.items():
        ref=restore_ref[m,'0',t,k,s]
        assert r['jobs']=='64' and all(r[x]==ref[x] for x in ('cycles','exceptions'))
    for key,r in lookup(550,'policy tail_ns skew seed').items():
        assert r['ram']=='2' and int(r['exceptions'])>0
        assert all(r[x]==restore_rtl[key][x] for x in ('cycles','exceptions'))
    for n in (551,552):
        phases=lookup(n,'policy placement pair seed')
        for (m,p,k,s),r in phases.items():
            assert (m,p,k[::-1],s) in phases
            assert 0<=int(r['late'])<=int(r['closed'])
            assert 0<min(int(r['mid0']),int(r['mid1']))<max(int(r['mid0']),int(r['mid1']))<int(r['cycles'])
            assert abs(float(r['us'])*float(r['mhz'])-int(r['cycles']))<1e-8
            if n==551:
                assert p=='0' and r['mhz']=='100'
            elif m in ('fixed','bypass'):
                assert r['mhz']==clocks[{'fixed':'both','bypass':'wait_bypass'}[m],p]
            else:
                price=watch['16','16',p] if m=='once' else reversible['16',m,p]
                assert r['mhz']==price['mhz']
        if n==551:
            phase_ref=phases
    spans=lookup(553,'policy pair seed span')
    for (m,k,s,b),r in spans.items():
        assert int(b) in (1,2,4,8,16) and int(r['cycles'])>=1024
        if b=='16':
            assert all(r[x]==phase_ref[m,'0',k,s][x] for x in ('cycles','closed'))
    phase_rtl=lookup(554,'policy pair seed span')
    for key,r in phase_rtl.items():
        assert r['jobs']=='64' and all(r[x]==spans[key][x] for x in ('cycles','closed'))
    for key,r in lookup(555,'policy pair seed span').items():
        assert r['ram']=='2' and all(r[x]==phase_rtl[key][x] for x in ('cycles','closed'))
    lut=lookup(556,'seed split gate mode domain')
    for n in (557,558):
        for key,r in lookup(n,'seed split gate mode domain').items():
            assert key not in lut
            lut[key]=r
    for (s,p,g,m,d),r in lut.items():
        assert sorted(p)==list('0123') and 201<=int(s)<=206
        assert r['step']=='400' and int(r['n'])=={'329':11316,'364':32660}[d]
        assert float(r['nll'])>0 and 0<=float(r['acc'])<=1
        if g in ('bound','flat','frozen'):
            assert int(r['params'])=={'bound':264960,'flat':265216,'frozen':264704}[g]
    for (s,m,d),r in lookup(559,'seed mode domain').items():
        ref=lut[s,'0123','bound',m,d]
        assert 0<=int(r['soft_hard_flips'])<=int(ref['n']) and 0<=int(r['constants'])<=64
        if m=='hard':
            assert all(abs(float(r['hard_'+x])-float(ref[x]))<1e-6 for x in ('nll','acc'))
    freq=lookup(560,'domain group')
    hybrid=lookup(561,'seed gate mode domain path group')
    def check_groups(parts):
        values=[parts[k] for k in ('repeat','new_target','unseen')]
        total=int(parts['all']['n'])
        assert total==sum(int(v['n']) for v in values)
        for x in ('acc','nll'):
            assert abs(sum(int(v['n'])*float(v[x]) for v in values)/total-float(parts['all'][x]))<1e-8
    labels=('all','repeat','new_target','unseen')
    for d in ('329','364'):
        check_groups({k:freq[d,k] for k in labels})
    for (s,g,m,d,path,k),r in hybrid.items():
        assert r['n']==freq[d,k]['n']
        if k=='all':
            check_groups({label:hybrid[s,g,m,d,path,label] for label in labels})
            if path=='net':
                ref=lut[s,'0123',g,m,d]
                assert all(abs(float(r[x])-float(ref[x]))<1e-5 for x in ('nll','acc'))
    calibrated={}
    for n in range(562,566):
        gates=lookup(n,'seed policy address domain')
        for (s,pol,kind,d),r in gates.items():
            table=list(map(int,r['table'].split()))
            assert len(table)==16 and min(table)>=0 and max(table)<=16
            assert 0<=int(r['skip'])<=int(r['n'])==int(freq[d,'all']['n'])
            assert 0<=float(r['acc'])<=1 and float(r['nll'])>0
            assert r['table']==gates[s,pol,kind,'329']['table']
            if kind=='joint':
                assert r['skip']=='0'
            if n in (563,564):
                assert all(v%(16>>int(pol))==0 for v in table)
            if n==565:
                assert r['table']==calibrated[563,s,'4',kind,d]['table']
                if pol=='16':
                    assert all(r[x]==calibrated[563,s,'4',kind,d][x] for x in ('nll','acc','skip'))
            calibrated[n,s,pol,kind,d]=r
    for (s,pol,kind),r in lookup(566,'seed policy address').items():
        ref=calibrated[563 if pol in ('0','4') else 564,s,pol,kind,'329']
        assert len(set(ref['table'].split()))==int(r['distinct'])
        assert 0<=int(r['lut4'])<=5 and r['checked']=='16'
    for (st,pol,d),r in lookup(567,'stage policy domain').items():
        ref=calibrated[int(st),'201',pol,'count',d]
        assert r['skip']==ref['skip'] and abs(float(r['nll'])-float(ref['nll']))<1e-5
        assert min(float(r['dense_ns']),float(r['sparse_ns']))>0
        assert 0<=int(r['flips'])<=int(r['n']) and float(r['error'])>=0
    prior=lookup(567,'stage policy domain')
    for n in (568,569,570,573):
        for (st,pol,d,b,i),r in lookup(n,'stage policy domain batch repeat').items():
            ref=prior[st,pol,d]
            assert all(r[k]==ref[k] for k in ('skip','n'))
            assert b in (('32','256') if n==570 else ('256',)) and i in ('0','1')
            assert abs(float(r['nll'])-float(ref['nll']))<1e-6
            assert int(r['flips'])==0 and float(r['error'])<1e-5
            for j,k in enumerate(('full','sparse')):
                assert int(r[k])==int(r['lookup'+str(j)])+int(r['mix'+str(j)])
                assert min(int(r['lookup'+str(j)]),int(r['mix'+str(j)]))>0
    rom=lookup(571,'domain stage policy')
    for (d,st,pol),r in rom.items():
        assert int(r['changed'])==0 and float(r['error'])==0
        assert int(r['bytes'])==int(r['entries'])*(2048+3)*8
        assert r['n']==(r['entries'] if d=='0' else prior[st,pol,d]['n'])
    for (d,),r in lookup(572,'domain').items():
        assert int(r['changed'])==0 and float(r['error'])==0
        ref=rom[d,'564','2']
        assert r['entries']==ref['entries'] and int(r['bytes'])<int(ref['bytes'])
        assert int(r['bytes'])==(int(r['entries'])*(int(r['width'])+3)+2048)*8
    sparse_rows=lookup(574,'domain')
    for (d,),r in sparse_rows.items():
        assert float(r['error'])<1e-14 and int(r['changed'])==0
        size=int(r['entries'])*(5*8+4)+4+2048*8+10*int(r['overrides'])
        assert size==int(r['bytes']) and r['entries']==rom[d,'564','2']['entries']
    for (st,pol,d,b,i),r in lookup(575,'stage policy domain batch repeat').items():
        ref=prior[st,pol,d]
        assert r['skip']==ref['skip'] and abs(float(r['nll'])-float(ref['nll']))<1e-6
        assert int(r['flips'])==0 and float(r['error'])<1e-5
        for j,k in enumerate(('full','sparse')):
            assert int(r[k])==int(r['lookup'+str(j)])+int(r['mix'+str(j)])>0
    decisions=lookup(576,'stage policy domain')
    for (st,pol,d),r in decisions.items():
        ref=prior[st,pol,d]
        assert r['basic']==ref['skip'] and r['n']==ref['n']
        assert int(r['basic'])<=int(r['guarded'])<=int(r['n'])
        assert r['basic_flips']==r['guarded_flips']=='0'
        assert abs(int(r['hits'])/int(r['n'])-float(calibrated[int(st),'201',pol,'count',d]['acc']))<1e-9
    for (st,pol,d,i),r in lookup(577,'stage policy domain repeat').items():
        assert r['n']==decisions[st,pol,d]['n'] and r['flips0']==r['flips1']=='0'
        assert min(int(r[x]) for x in ('expanded_ns','streamed_ns','guard_ns'))>0
    prev=0
    for (w,),r in lookup(578,'weight').items():
        assert r['n']==sparse_rows['0',]['entries'] and r['failures']==r['errors']=='0'
        assert 0<int(r['sampled'])<=int(r['n'])
        assert prev<=int(r['certified'])<=int(r['n'])-int(r['defeated'])
        prev=int(r['certified'])
    chains=lookup(579,'merge mode')
    for (merge,mode),r in chains.items():
        assert r['entries']==sparse_rows['0',]['entries']
        assert int(r['bytes'])==2048*8+35*int(r['nodes'])+4+4*int(r['updates'])
        assert int(r['flips'])==0 and float(r['error'])<1e-14
        if mode=='0':
            assert float(r['error'])==0
        if merge=='1':
            assert int(r['bytes'])<int(chains['0',mode]['bytes'])
    for (d,b,i),r in lookup(580,'domain batch repeat').items():
        assert b in ('32','256') and int(r['changed'])==0 and float(r['error'])<1e-14
        assert all(int(r[k])>0 for k in ('flat_ns','exact_ns','scaled_ns'))
    for n in (581,583):
        for (st,pol,d,i),r in lookup(n,'stage policy domain repeat').items():
            ref=decisions[st,pol,d]
            assert r['skip']==ref['guarded'] and r['hits']==ref['hits'] and r['n']==ref['n']
            assert all(int(v)>0 for k,v in r.items() if k.endswith('_ns'))
            assert all(int(v)==0 for k,v in r.items() if k.endswith('_flips'))
    for (a,delta),r in lookup(582,'weight delta').items():
        assert r['n']==chains['1','0']['entries'] and r['exact']==r['replay']=='0'
        assert all(0<=int(r[k])<=int(r['n']) for k in ('ties','scaled','fused'))
    print('Validated table lengths and selected cross-stage invariants:',sum(counts),'rows')


if __name__=='__main__':
    main()
